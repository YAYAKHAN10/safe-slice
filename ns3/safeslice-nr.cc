// Packet-level check of Safe-Slice allocations in ns-3 + 5G-LENA (nr).
//
// One gNB, one downlink UE per slice, one bandwidth part (BWP) per slice (hard isolation):
//   BWP 0 eMBB  <- NGBR_VIDEO_TCP_DEFAULT, 1400 B UDP packets
//   BWP 1 URLLC <- NGBR_LOW_LAT_EMBB,       200 B UDP packets
//   BWP 2 mMTC  <- NGBR_IMS,                100 B UDP packets
// Each input line is one control step: "id bw0 bw1 bw2 d0 d1 d2" (BWP widths in MHz, offered
// rates in Mbps). Traffic starts at --warm s (after attach and bearer set-up, which take a random
// time in random access); the next 0.05 s fill the queues and the following --sim s are measured.
// One line is printed: "id thr0 thr1 thr2 delay0 delay1 delay2" (Mbps, mean ms).
// All steps run in one process (Simulator::Destroy between them). Channel: 3GPP UMi LOS path loss
// with 5G-LENA's two-ray (FTR) fading; the full 3GPP fast-fading model gave run-to-run capacity
// swings of up to 14x for the same allocation at 30 m LOS, which would hide the allocation effect.
//
//   ./ns3 run "safeslice-nr --sim=0.4" < cases.txt
#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"

#include <iostream>
#include <sstream>

using namespace ns3;

static const NrQosFlow::FiveQi QCI[3] = {NrQosFlow::NGBR_VIDEO_TCP_DEFAULT, NrQosFlow::NGBR_LOW_LAT_EMBB,
                                      NrQosFlow::NGBR_IMS};
static const uint32_t PKT[3] = {1400, 200, 100};

static void
RunStep(const std::string& id, const double bw[3], const double rate[3], double simS, double warmS)
{
    Ipv4AddressGenerator::Reset();
    NodeContainer gnb(1), ues(3);
    MobilityHelper mob;
    Ptr<ListPositionAllocator> pos = CreateObject<ListPositionAllocator>();
    pos->Add(Vector(0, 0, 10));
    for (int k = 0; k < 3; ++k)
    {
        pos->Add(Vector(30, 5.0 * k, 1.5));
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
    ch->ConfigureFactories("UMi", "LOS", "TwoRay");
    ch->SetPathlossAttribute("ShadowingEnabled", BooleanValue(false));
    ch->AssignChannelsToBands({bands[0], bands[1], bands[2]});
    auto bwps = CcBwpCreator::GetAllBwps({bands[0], bands[1], bands[2]});

    nr->SetUeAntennaAttribute("NumRows", UintegerValue(2));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(4));
    nr->SetUeAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(4));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(8));
    nr->SetGnbAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    const char* attr[3] = {"NGBR_VIDEO_TCP_DEFAULT", "NGBR_LOW_LAT_EMBB", "NGBR_IMS"};
    for (int k = 0; k < 3; ++k)
    {
        nr->SetGnbBwpManagerAlgorithmAttribute(attr[k], UintegerValue(k));
        nr->SetUeBwpManagerAlgorithmAttribute(attr[k], UintegerValue(k));
    }
    NetDeviceContainer gnbDev = nr->InstallGnbDevice(gnb, bwps);
    NetDeviceContainer ueDev = nr->InstallUeDevice(ues, bwps);
    double txW = std::pow(10.0, 35.0 / 10); // 35 dBm in total, split by bandwidth
    for (int k = 0; k < 3; ++k)
    {
        NrHelper::GetGnbPhy(gnbDev.Get(0), k)->SetAttribute("Numerology", UintegerValue(1));
        NrHelper::GetGnbPhy(gnbDev.Get(0), k)
            ->SetAttribute("TxPower", DoubleValue(10 * std::log10(bw[k] / total * txW)));
    }

    auto [remote, remoteAddr] = epc->SetupRemoteHost("100Gb/s", 2500, Seconds(0));
    InternetStackHelper internet;
    internet.Install(ues);
    Ipv4InterfaceContainer ueIp = epc->AssignUeIpv4Address(ueDev);
    nr->AttachToClosestGnb(ueDev, gnbDev);

    ApplicationContainer apps;
    for (int k = 0; k < 3; ++k)
    {
        uint16_t port = 1000 + k;
        apps.Add(UdpServerHelper(port).Install(ues.Get(k)));
        UdpClientHelper cl;
        cl.SetAttribute("MaxPackets", UintegerValue(0xFFFFFFFF));
        cl.SetAttribute("PacketSize", UintegerValue(PKT[k]));
        cl.SetAttribute("Interval", TimeValue(Seconds(PKT[k] * 8.0 / std::max(rate[k], 1e-3) / 1e6)));
        cl.SetAttribute("Remote", AddressValue(addressUtils::ConvertToSocketAddress(ueIp.GetAddress(k), port)));
        apps.Add(cl.Install(remote));
        Ptr<NrQosRule> rule = Create<NrQosRule>();
        NrQosRule::PacketFilter pf;
        pf.localPortStart = port;
        pf.localPortEnd = port;
        rule->Add(pf);
        nr->ActivateDedicatedQosFlow(ueDev.Get(k), NrQosFlow(QCI[k]), rule);
    }
    apps.Start(Seconds(warmS));
    apps.Stop(Seconds(warmS + 0.05 + simS));

    FlowMonitorHelper fmh;
    NodeContainer ends(remote);
    ends.Add(ues);
    Ptr<FlowMonitor> mon = fmh.Install(ends);
    Simulator::Schedule(Seconds(warmS + 0.05), [mon]() { mon->ResetAllStats(); });
    Simulator::Stop(Seconds(warmS + 0.05 + simS));
    Simulator::Run();

    double thr[3] = {0, 0, 0}, dly[3] = {0, 0, 0};
    auto cls = DynamicCast<Ipv4FlowClassifier>(fmh.GetClassifier());
    for (auto& [fid, st] : mon->GetFlowStats())
    {
        int k = cls->FindFlow(fid).destinationPort - 1000;
        if (k < 0 || k > 2)
        {
            continue;
        }
        thr[k] = st.rxBytes * 8.0 / simS / 1e6;
        dly[k] = st.rxPackets ? 1000 * st.delaySum.GetSeconds() / st.rxPackets : 1e9;
    }
    std::cout << id;
    for (double v : thr)
    {
        std::cout << " " << v;
    }
    for (double v : dly)
    {
        std::cout << " " << v;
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
    cmd.Parse(argc, argv);
    std::string line;
    while (std::getline(std::cin, line))
    {
        std::istringstream in(line);
        std::string id;
        double bw[3], rate[3];
        if (in >> id >> bw[0] >> bw[1] >> bw[2] >> rate[0] >> rate[1] >> rate[2])
        {
            RunStep(id, bw, rate, simS, warmS);
        }
    }
    return 0;
}
