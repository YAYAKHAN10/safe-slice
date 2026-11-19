// Closed-loop packet-level evaluation of Safe-Slice in ns-3 + 5G-LENA (journal v2, ANALYSIS_PLAN_v2 D3).
//
// Differences from safeslice-nr.cc (v1, kept for reproducibility):
//   * several UEs per slice (default 10 eMBB / 5 URLLC / 20 mMTC), placed uniformly in an annulus
//     35-250 m around a 25 m gNB; the placement depends only on the line's `place` field (one placement
//     per episode, so the users stay the same across the steps of an episode);
//   * 3GPP TR 38.901 UMa path loss with probabilistic LOS/NLOS and shadowing; two-ray (FTR) fast fading
//     (amendment v2.6: with 3GPP fast fading and one run per step the random draw dominated the outcome);
//     the fading RNG run is the line's `run` field;
//   * bursty traffic inside the step: each UE's flow is an on/off source (exponential on and off
//     periods, mean 50 ms, peak rate 2x the mean), i.e. a 2-state MMPP whose mean equals the trace;
//   * gNB transmit power at a constant 43 dBm / 30 MHz per MHz of BWP (the calibration's power density).
//   * the sources stop at the end of the measured window and the simulation runs --drain s longer, so a packet
//     sent in the window counts as served if it is delivered (queues built by bursts drain as they would
//     within a 10-min step); delay includes that queueing.
// One BWP per slice (hard isolation), sized by the driver from the allocation and the per-slice
// spectral efficiency measured for this channel (ns3_closed_loop.py calibrate).
//
// Input line:  "id bw0 bw1 bw2 d0 d1 d2 place run"   (MHz, Mbps, integers)
// Output line: "id thr0 thr1 thr2 delay0 delay1 delay2 tx0 tx1 tx2"  (slice throughput in Mbps summed over its
//              UEs, packet-weighted mean delay in ms (1e9 if no packet arrived), and the rate actually sent by
//              the bursty sources during the window, Mbps - the reference for the served fraction)
//
//   ./ns3 run "safeslice-nr-v2 --sim=0.4" < cases.txt
#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"

#include <cmath>
#include <iostream>
#include <random>
#include <sstream>

using namespace ns3;

static const NrQosFlow::FiveQi QCI[3] = {NrQosFlow::NGBR_VIDEO_TCP_DEFAULT, NrQosFlow::NGBR_LOW_LAT_EMBB,
                                      NrQosFlow::NGBR_IMS};
static const uint32_t PKT[3] = {1400, 200, 100};
static uint32_t NUE[3] = {10, 5, 20};
static uint32_t GNB_ANT[2] = {4, 8}, UE_ANT[2] = {1, 2};

static double DRAIN_S = 0.1;
// transmit power per MHz: 43 dBm over the 30 MHz used to calibrate the spectral efficiencies, so a slice's
// capacity per MHz does not depend on how much spectrum the other slices use (amendment v2.4)
static double PSD_DBM_PER_MHZ = 43.0 - 10 * std::log10(30.0); // after the window the sources stop and queued packets may still be delivered

static void
RunStep(const std::string& id, const double bw[3], const double rate[3], uint32_t place, uint32_t run,
        double simS, double warmS)
{
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(1 + run);
    Ipv4AddressGenerator::Reset();
    uint32_t nTot = NUE[0] + NUE[1] + NUE[2];
    NodeContainer gnb(1), ues(nTot);
    std::vector<int> sliceOf;
    for (int k = 0; k < 3; ++k)
    {
        for (uint32_t u = 0; u < NUE[k]; ++u)
        {
            sliceOf.push_back(k);
        }
    }
    MobilityHelper mob;
    Ptr<ListPositionAllocator> pos = CreateObject<ListPositionAllocator>();
    pos->Add(Vector(0, 0, 25));
    std::mt19937 gen(1000003u * place + 17u);           // placement: per episode, independent of `run`
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (uint32_t u = 0; u < nTot; ++u)
    {
        double r = std::sqrt(35.0 * 35.0 + U(gen) * (250.0 * 250.0 - 35.0 * 35.0)); // uniform in the annulus
        double a = 2 * M_PI * U(gen);
        pos->Add(Vector(r * std::cos(a), r * std::sin(a), 1.5));
    }
    mob.SetPositionAllocator(pos);
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mob.Install(gnb);
    mob.Install(ues);

    auto epc = CreateObject<NrPointToPointEpcHelper>();
    auto bf = CreateObject<IdealBeamformingHelper>();
    auto nr = CreateObject<NrHelper>();
    nr->SetBeamformingHelper(bf);
    nr->SetEpcHelper(epc);
    nr->SetAttribute("UseIdealRrc", BooleanValue(true));
    bf->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));
    epc->SetAttribute("S1uLinkDelay", TimeValue(MilliSeconds(0)));
    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(50 * 1024 * 1024));

    CcBwpCreator creator;
    std::vector<OperationBandInfo> bands(3);
    double fc = 3.5e9, total = 0;
    for (int k = 0; k < 3; ++k)
    {
        CcBwpCreator::SimpleOperationBandConf conf(fc + bw[k] * 0.5e6, bw[k] * 1e6, 1);
        bands[k] = creator.CreateOperationBandContiguousCc(conf);
        fc += bw[k] * 1e6 + 1e6; // 1 MHz guard between slices
        total += bw[k];
    }
    auto ch = CreateObject<NrChannelHelper>();
    ch->ConfigureFactories("UMa", "Default", "TwoRay");   // amendment v2.6: two-ray fast fading
    ch->SetPathlossAttribute("ShadowingEnabled", BooleanValue(true));
    ch->AssignChannelsToBands({bands[0], bands[1], bands[2]});
    auto bwps = CcBwpCreator::GetAllBwps({bands[0], bands[1], bands[2]});

    nr->SetUeAntennaAttribute("NumRows", UintegerValue(UE_ANT[0]));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(UE_ANT[1]));
    nr->SetUeAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(GNB_ANT[0]));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(GNB_ANT[1]));
    nr->SetGnbAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    const char* attr[3] = {"NGBR_VIDEO_TCP_DEFAULT", "NGBR_LOW_LAT_EMBB", "NGBR_IMS"};
    for (int k = 0; k < 3; ++k)
    {
        nr->SetGnbBwpManagerAlgorithmAttribute(attr[k], UintegerValue(k));
        nr->SetUeBwpManagerAlgorithmAttribute(attr[k], UintegerValue(k));
    }
    NetDeviceContainer gnbDev = nr->InstallGnbDevice(gnb, bwps);
    NetDeviceContainer ueDev = nr->InstallUeDevice(ues, bwps);
    nr->AssignStreams(gnbDev, 100);
    nr->AssignStreams(ueDev, 200);
    for (int k = 0; k < 3; ++k)
    {
        NrHelper::GetGnbPhy(gnbDev.Get(0), k)->SetAttribute("Numerology", UintegerValue(1));
        NrHelper::GetGnbPhy(gnbDev.Get(0), k)
            ->SetAttribute("TxPower", DoubleValue(PSD_DBM_PER_MHZ + 10 * std::log10(bw[k])));
    }

    auto [remote, remoteAddr] = epc->SetupRemoteHost("100Gb/s", 2500, Seconds(0));
    InternetStackHelper internet;
    internet.Install(ues);
    Ipv4InterfaceContainer ueIp = epc->AssignUeIpv4Address(ueDev);
    nr->AttachToClosestGnb(ueDev, gnbDev);

    ApplicationContainer apps;
    for (uint32_t u = 0; u < nTot; ++u)
    {
        int k = sliceOf[u];
        uint16_t port = 1000 + k;
        apps.Add(PacketSinkHelper("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port))
                     .Install(ues.Get(u)));
        double ueRate = std::max(rate[k] / NUE[k], 1e-3) * 1e6; // bit/s, mean
        OnOffHelper src("ns3::UdpSocketFactory", InetSocketAddress(ueIp.GetAddress(u), port));
        src.SetAttribute("PacketSize", UintegerValue(PKT[k]));
        src.SetAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(2 * ueRate))));
        src.SetAttribute("OnTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.05]"));
        src.SetAttribute("OffTime", StringValue("ns3::ExponentialRandomVariable[Mean=0.05]"));
        apps.Add(src.Install(remote));
        Ptr<NrQosRule> rule = Create<NrQosRule>();
        NrQosRule::PacketFilter pf;
        pf.localPortStart = port;
        pf.localPortEnd = port;
        rule->Add(pf);
        nr->ActivateDedicatedQosFlow(ueDev.Get(u), NrQosFlow(QCI[k]), rule);
    }
    apps.Start(Seconds(warmS));
    apps.Stop(Seconds(warmS + 0.05 + simS));

    FlowMonitorHelper fmh;
    NodeContainer ends(remote);
    ends.Add(ues);
    Ptr<FlowMonitor> mon = fmh.Install(ends);
    Simulator::Schedule(Seconds(warmS + 0.05), [mon]() { mon->ResetAllStats(); });
    Simulator::Stop(Seconds(warmS + 0.05 + simS + DRAIN_S));
    Simulator::Run();

    double bytes[3] = {0, 0, 0}, dsum[3] = {0, 0, 0}, npk[3] = {0, 0, 0}, txb[3] = {0, 0, 0};
    auto cls = DynamicCast<Ipv4FlowClassifier>(fmh.GetClassifier());
    for (auto& [fid, st] : mon->GetFlowStats())
    {
        int k = cls->FindFlow(fid).destinationPort - 1000;
        if (k < 0 || k > 2)
        {
            continue;
        }
        bytes[k] += st.rxBytes;
        txb[k] += st.txBytes;
        dsum[k] += st.delaySum.GetSeconds();
        npk[k] += st.rxPackets;
    }
    std::cout << id;
    for (int k = 0; k < 3; ++k)
    {
        std::cout << " " << bytes[k] * 8.0 / simS / 1e6;
    }
    for (int k = 0; k < 3; ++k)
    {
        std::cout << " " << (npk[k] > 0 ? 1000 * dsum[k] / npk[k] : 1e9);
    }
    for (int k = 0; k < 3; ++k)
    {
        std::cout << " " << txb[k] * 8.0 / simS / 1e6;
    }
    std::cout << std::endl;
    Simulator::Destroy();
}

int
main(int argc, char* argv[])
{
    double simS = 0.4, warmS = 0.3;
    CommandLine cmd(__FILE__);
    cmd.AddValue("sim", "measured seconds per control step", simS);
    cmd.AddValue("warm", "seconds before traffic starts (attach)", warmS);
    cmd.AddValue("ues0", "eMBB UEs", NUE[0]);
    cmd.AddValue("ues1", "URLLC UEs", NUE[1]);
    cmd.AddValue("ues2", "mMTC UEs", NUE[2]);
    cmd.AddValue("gnbRows", "gNB antenna rows", GNB_ANT[0]);
    cmd.AddValue("gnbCols", "gNB antenna columns", GNB_ANT[1]);
    cmd.AddValue("ueRows", "UE antenna rows", UE_ANT[0]);
    cmd.AddValue("ueCols", "UE antenna columns", UE_ANT[1]);
    cmd.AddValue("drain", "seconds after the window in which queued packets may still arrive", DRAIN_S);
    cmd.Parse(argc, argv);
    std::string line;
    while (std::getline(std::cin, line))
    {
        std::istringstream in(line);
        std::string id;
        double bw[3], rate[3];
        uint32_t place = 0, run = 0;
        if (in >> id >> bw[0] >> bw[1] >> bw[2] >> rate[0] >> rate[1] >> rate[2] >> place >> run)
        {
            RunStep(id, bw, rate, place, run, simS, warmS);
        }
    }
    return 0;
}
