from mxlpy import Derived, Model, InitialAssignment
from mxlbricks import names as n
from mxlbricks.fns import mass_action_1s, mass_action_2s, moiety_1, value
import numpy as np
from typing import cast
from scipy.special import expit
from mxlbricks.utils import filter_stoichiometry

### PSII and PSI ###
def moiety_3(c1, c2, c3, total):
    c4 = total - c1 - c2 - c3
    return c4

def normalize_concentration(concentration, total):
        return concentration / total

def normalize_2_concentrations(c1, c2, total):
        return (c1 + c2) / total

def mass_action_22_rev(s1, s2, p1, p2, kf, keq):
        return kf * s1 * s2 - (kf / keq) * p1 * p2

def kquencher(s, q, kH_Qslope, kH0):
        return (kH0 + kH_Qslope * q) * s

def vPS1(P700FA, ps2cs, pfd):
        return (1 - ps2cs) * pfd * P700FA

def vMehler(PSI_red_acceptor, O2ext, kMehler):
        return kMehler * O2ext * PSI_red_acceptor

def Fluo(Q, B0, B2, ps2cs, k2, kF, kH_Qslope, kH0):
        kH = kH0 + kH_Qslope * Q
        return (ps2cs * kF * B0) / (kF + k2 + kH) + (ps2cs * kF * B2) / (kF + kH)

def _keq_pcp700(E0_PC, F, E0_P700, RT):
        DG = -(-E0_PC * F) + (-E0_P700 * F)
        return np.exp(-DG / RT)

def _keq_faf_d(E0_FA, F, E0_Fd, RT):
        DG = -(-E0_FA * F) + (-E0_Fd * F)
        return np.exp(-DG / RT)

### b6f ###
    
def four_div_by(x: float) -> float:
        return 4.0 / x


def k_b6f(pH, delta_psi, psi_reg, pKreg, b6f_content, max_b6f, nH):
        pHmod = 1 / (1 + 10 ** (nH * (pKreg - pH)))
        #psi_mod = (1 / (10 ** (delta_psi/0.059) - psi_reg) + 1)
        return pHmod * b6f_content * max_b6f

"""def vb6f_2024(PC, PCred, PQ, PQred, k_b6f, Keq):
        f = PQred / (PQred + PQ)
        return f * PC * k_b6f - (1 - f) * PCred * (k_b6f / Keq)"""

def vb6f_2024(PC, PCred, PQ, PQred, k_b6f, Keq):
     return k_b6f * (PQred * PC**2 - PQ * PCred**2 / Keq)

def reversible_mass_action_1s_1p(s, p, kf, kb):
    return kf*s - kb*p

def half(x):
    return x/2


def rate_leak(protons_lumen, protons, k_leak):
    return k_leak * (protons_lumen - protons)

def rate_protonation_hill(
    Vx: float,
    H: float,
    k_fwd: float,
    nH: float,
    kphSat: float,
) -> float:
    """Hill-type deepoxidase rate activated by lumenal proton concentration."""
    return k_fwd * (H**nH / (H**nH + protons_stroma(kphSat) ** nH)) * Vx


def protons_lumen(pH_lumen: float) -> float:
        return (10**(-pH_lumen))/2.5e-4

def protons_stroma(pH_stroma:float):
    return (10**(-pH_stroma))/3.2e-5

def vATPsynthase_mod(ATP, ATP_activity, ATP_pmf_activity, k_ATPsynthase, ADP, Keq_ATP, convf):
    return ATP_activity * ATP_pmf_activity * k_ATPsynthase * (ADP / convf - ATP / convf /Keq_ATP)

def ATP_pmf_activity(pK0E, b, pH_lumen, pH, F, RT, delta_psi):
    pmf = delta_psi-np.log(10)*((RT)/F)*(pH_lumen-pH)
    x = np.log(10**(-pK0E)) + b*(pmf*F)/(RT)
    return (np.e**x)/(1+np.e**x)

"""def vATPactivity(ATPactivity: float, light: float,  kActATPase: float,  kDeactATPase: float) -> float:
    switch = light > 0. 
    v = kActATPase * switch * (1 - ATPactivity) - kDeactATPase * (1-switch) * ATPactivity
    return v"""

def vATPactivity(ATPactivity: float, light: float, kActATPase: float, kDeactATPase: float) -> float:
    """Activation of ATP synthase by light"""
    return (kActATPase * (1 - ATPactivity) / (1 + np.exp(-(light - 5) / 0.05))
            - kDeactATPase * ATPactivity / (1 + np.exp((light - 5) / 0.05)))

def ATP_pmf_activity2(pK0E, b, pH_lumen, pH, F, RT, delta_psi):
    pmf = delta_psi-np.log(10)*((RT)/F)*(pH_lumen-pH)
    x = np.log(10**(-pK0E)) + b*(pmf*F)/(RT)
    return (np.e**x)/(1+np.e**x)


def ATP_pmf_activity3(pmf_in_v, ATPactivity):
    f_red = 1 / (1 + np.exp(-(pmf_in_v*1000 - 140) / 12))
    f_ox  = 1 / (1 + np.exp(-(pmf_in_v*1000 - 200)  / 12))
    return ATPactivity * f_red + (1 - ATPactivity) * f_ox


def deltapH(pH, pH_lumen, dG):
    return dG * (pH - pH_lumen)

def pmf(deltapH, delta_psi, F):
    return F * delta_psi + deltapH

def pmf_in_V(delta_psi, pH_lumen, pH, RT, F):
    return delta_psi-np.log(10)*((RT)/F)*(pH_lumen-pH)

def voltage_turnover_molChl_per_mmol(capacitance_specific: float, molChl_per_area_membrane: float, F: float ) -> float:
    area_permolChl = 1/molChl_per_area_membrane
    voltage = F/(capacitance_specific*area_permolChl)
    return voltage

def initial_delta_psi(pH: float, pH_lumen: float, R: float, F: float, T: float) -> float:
    """
    Estimation of delta psi in the dark - assuming delta_pH and delta_psi have equal contribution to pmf
    """
    return np.log(10)*((R*T)/F)*(pH-pH_lumen)

def Keq_ATP(pmf, DeltaG0_ATP, Pi_mol,HPR, RT):
    DG = DeltaG0_ATP - HPR * pmf
    Keq = Pi_mol * np.exp(-DG / RT)
    return Keq

def Keq_cytb6f(pH, pmf, F, E0_PQ, E0_PC, RT, dG_pH):
    DG1 = -2 * F * E0_PQ
    DG2 = -F * E0_PC
    DG = -(DG1 + 2 * dG_pH * pH) + 2 * DG2 + 2 * pmf
    Keq = np.exp(-DG / RT)
    return Keq

def neg_value(x):
    return -x

def value(x):
    return x

def x_multiply_by_two(x):
    return 2*x

def x_multiply_by_three(x):
    return 3*x

def x_multiply_by_four(x):
    return 4*x

def x_multiply_by_neg_one(x):
    return -1* x

def neg_one_div(x):
    return -1/x

def one_div(x):
    return 1/x

def two_div(x):
    return 2/x

def six_div(x):
    return 6/x

def neg_two_div(x):
    return -2/x

def neg_four_div(x):
    return -4/x

def four_div(x):
    return 4/x

def atp_div(HPR,x):
    return HPR/x

def neg_atp_div(HPR,x):
    return -HPR/x

def atp_multiply(HPR,x):
    return -HPR*x

def reg_KEA(pH, ATP, KEA3_pH_reg, KEA3_ATP_treshold):
    """pH_inhib = 0.9 * expit(-(pH - KEA3_pH_reg) / 0.001)
    #pH_inhib= (1-0.1)/(1+np.exp((pH-KEA3_pH_reg)/0.001))
    ATP_inhib = (1-0.1)/(1+np.exp((KEA3_ATP_treshold-ATP)/0.01))
    #ATP_inhib = (1-0.1)/(1+np.exp((ATP-KEA3_ATP_treshold)/0.01))
    return pH_inhib * ATP_inhib"""
    return ((1 - 0.1) / (1 + np.exp((pH - KEA3_pH_reg) / 0.001))
            * (1 - 0.1) / (1 + np.exp((KEA3_ATP_treshold - ATP) / 0.01)))

"""def DG_K(Klumen, Kstroma, delta_psi, RT, F):
    return (-(RT/F)*np.log10(np.clip(Kstroma/Klumen, 1e-12, 1e12))  + delta_psi) *F"""

def DG_K(Klumen, Kstroma, delta_psi, RT, F):
    return (-(RT / F) * np.log(Kstroma / Klumen) / np.log(10) + delta_psi) * F

def Cl_driving_force(delta_psi, Cl_lumen, Cl_stroma, RT, F): #correct
    Cl_driving_force = ((RT/F)*np.log10(Cl_stroma/Cl_lumen) + delta_psi) * F
    return Cl_driving_force 

def Keq_NDH1(pmf, E0_Fd, F, E0_PQ, pHstroma, dG_pH, RT):
    DG1 = -E0_Fd * F
    DG2 = -2 * E0_PQ * F
    DG = -2 * DG1 + DG2 + 2 * dG_pH * pHstroma + 4 * pmf
    K = np.exp(-DG / RT)
    return K

def vKEA(Klumen, H, Kstroma, k_KEA,  Hstroma, reg_KEA, Ktotal):
    v_KEA = k_KEA * (H*(Kstroma/Ktotal) - Hstroma*(Klumen/Ktotal)) * reg_KEA
    return np.maximum(v_KEA,0)

def v_voltage_K_channel(delta_psi_ions, Klumen, Kstroma, DG_K, perm_K, K_delta_psi_treshold):
    voltage_dependence = ((1-0.1)/(1+np.exp(-(delta_psi_ions-K_delta_psi_treshold)/0.001)))
    v_K = perm_K * DG_K * voltage_dependence * (Klumen/Kstroma) # why divided K_total/2
    return v_K

def vK_leak(kK_leak, K_lumen, K_stroma, PQ, Cl_leak_PQ, total_div):
    activation = (1-0.1)/(1+np.exp(-(PQ-Cl_leak_PQ)/0.1))
    vK_leak = kK_leak* ((K_stroma-K_lumen)**2)/(total_div) * activation
    return vK_leak

def vVCCN1(Cl_stroma, Cl_lumen, Cl_driving_force,delta_psi_ions, k_VCCN1, VCCN_delta_psi_treshold):
    voltage_gate = ((1-0.1)/(1+np.exp(-(delta_psi_ions-VCCN_delta_psi_treshold)/0.001)))
    return voltage_gate*k_VCCN1*Cl_driving_force*(Cl_stroma/Cl_lumen)

def vClCe(Cl_lumen, Cl_stroma, kClCe, PQ, Cl_driving_force, ClCe_PQ): #correct
    activation = (0.2-0.1)/(1+np.exp(-(PQ-ClCe_PQ)/0.1))
    vClCe = kClCe* activation *Cl_driving_force*(Cl_stroma/Cl_lumen)
    return vClCe

def ClCe_activation(ATP, ClCe_ATP_threshold):
    return (1-0.1)/(1+np.exp((ATP-ClCe_ATP_threshold)/0.01))

def ClCe_bi(Cl_lumen, Cl_stroma, kClCe, activation): #correct
    vClCe = kClCe*(Cl_stroma-Cl_lumen) * activation 
    return vClCe    

def ClCe_CH(Cl_lumen, Cl_stroma, kClCe, activation, protons, protons_lumen): #correct
    vClCe = kClCe*((Cl_lumen*protons)/(protons_lumen*Cl_stroma)) * activation 
    return vClCe    

def vCl_leak(kCl_leak, Cl_lumen, Cl_stroma, PQ, Cl_leak_PQ, total_div):
    activation = (1-0.1)/(1+np.exp(-(PQ-Cl_leak_PQ)/0.1))
    #vCl_leak = kCl_leak* (Cl_lumen/Cl_stroma) * activation
    vCl_leak = kCl_leak* ((Cl_lumen-Cl_stroma)**2)/(total_div) * activation
    return vCl_leak

def vNDH1(A1, Fdred, PQ, pHlumen, kNDH1):
        return kNDH1 * ((Fdred ** 2) * PQ) * ((1-0.1)/(1+np.exp(-((A1-0.02)/0.01))))*(10**(pHlumen-6.5)/(10**(pHlumen-6.5)+0.5))

def squared(x):
    return x**2

def dynamic_bH2(pH, bH_min, bH_max, pH_min, pH_max, k):
    return bH_min + (bH_max - bH_min) * (np.exp(k*(pH-pH_min))-1)/ (np.exp(k*(pH_max-pH_min))-1)

def dynamic_bH3(pH, bH_min, bH_max, pH_mid, k):
    return bH_min + (bH_max - bH_min) / (1 + np.exp(k * (pH - pH_mid)))

def dynamic_bH(pH, scale_bH):
     return (70 / (np.log(10)*(10**-pH)/2.5e-4))/scale_bH

def vPSII(ps2cs, light, kb, b0, b1, dpsi, RT, F):
     keq = kb * np.exp(0.3 * F * dpsi / (RT)) * b1
     return ps2cs * light * b0 - b1 * (ps2cs/keq)
     

def _quencher(
    Psbs: float,
    Vx: float,
    Psbsp: float,
    Zx: float,
    y0: float,
    y1: float,
    y2: float,
    y3: float,
) -> float:
    """co-operative 4-state quenching mechanism
    gamma0: slow quenching of (Vx - protonation)
    gamma1: fast quenching (Vx + protonation)
    gamma2: fastest possible quenching (Zx + protonation)
    gamma3: slow quenching of Zx present (Zx - protonation)
    """
    return y0 * Vx * Psbs + y1 * Vx * Psbsp + y2 * Zx * Psbsp + y3 * Zx * Psbs


def lumped_photorespiration(k_pr, pgo, atp, nadph, km_atp, km_nadph):
    return k_pr * pgo * atp / (atp + km_atp) * nadph / (nadph + km_nadph)

def _rate_poolman_5i(
    rubp: float,
    pga: float,
    co2: float,
    o2: float, 
    vmax: float,
    kms_rubp: float,
    kms_co2: float,
    kms_o2: float,
    # inhibitors
    ki_pga: float,
    fbp: float,
    ki_fbp: float,
    sbp: float,
    ki_sbp: float,
    pi: float,
    ki_p: float,
    nadph: float,
    ki_nadph: float,
) -> float:
    top = vmax * rubp * co2
    btm = (
        rubp
        + kms_rubp
        * (
            1
            + pga / ki_pga
            + fbp / ki_fbp
            + sbp / ki_sbp
            + pi / ki_p
            + nadph / ki_nadph
        )
    ) * (co2 + kms_co2 *(1.0 + o2 / kms_o2)) # competitive inhibtion term of o2 on co2 
    return top / btm


def vmax_o(vmax_rubisco):
    return vmax_rubisco*0.21

def _rate_poolman_o2(
    rubp: float,
    pga: float,
    co2: float, 
    o2: float,
    vmax_o: float,
    kms_rubp: float,
    kms_co2: float,
    kms_o2: float,
    # inhibitors
    ki_pga: float,
    fbp: float,
    ki_fbp: float,
    sbp: float,
    ki_sbp: float,
    pi: float,
    ki_p: float,
    nadph: float,
    ki_nadph: float,
) -> float:
    top = vmax_o * rubp * o2
    btm = (
        rubp
        + kms_rubp
        * (
            1
            + pga / ki_pga
            + fbp / ki_fbp
            + sbp / ki_sbp
            + pi / ki_p
            + nadph / ki_nadph
        )
    ) * (o2 + kms_o2 *(1+co2 / kms_co2)) # competitive inhibtion term of co2 on o2 
    return top / btm




def build_full_model(
    m: Model,
    *,
    chl_lumen: str = "_lumen",
    lumen_reactions: list = ["B12", "b6f", "proton_leak", "atp_synthase"],
    stroma_reactions: list = ["B20", "b6f","atp_synthase", "proton_leak", ], #n.fnr(), n.gadph()
    ClCe: str = "exporter",
    dynamic_buffering: bool  = False,
    photorespiration: bool = False, 
) -> Model:
    """
    Changes:
    1. PSII + PSI dynamics
    2. b6f module photosynthetic control
    3. ATP synthase
    4. tracking pH and variable stroma
    3. delta psi and ion channels
    """
    
    ### PSII + PSI dynamics ###
    if dynamic_buffering == True:
        m.remove_parameter("bH")

        #m.add_parameter("scale_bH", 50)
        #m.add_derived("bH", dynamic_bH, args=["pH_lumen", "scale_bH"])
        m.add_parameters({
            "bH_min" : 100.0,      
            "bH_max" : 200.0,    
            #"pH_min" : 5.0,      
            #"pH_max" : 7.0,
            "pH_mid": 5.5,
            "k": np.log(10)  
            })
        """m.add_derived("bH", dynamic_bH2, 
                args=["pH_lumen", "bH_min", "bH_max", "pH_min", "pH_max", "k"])"""
        m.add_derived("bH", dynamic_bH3, 
                args=["pH_lumen", "bH_min", "bH_max", "pH_mid", "k"])
        
    m.remove_derived("keq_PCP700")
    m.remove_surrogate("ps2states")
    m.remove_surrogate("ps1states")
    m.remove_reaction(n.ps2())
    m.remove_reaction(n.ps1())
    m.remove_reaction(n.mehler())
    m.remove_reaction(n.ferredoxin_reductase())
    m.remove_derived("vmax_ferredoxin_reductase")
    m.remove_derived("keq_ferredoxin_reductase")
    m.remove_readout("Fluo")
    m.remove_derived("Q")
    m.remove_parameter("kcat_b6f")
    m.remove_parameter("E0_ferredoxin_reductase")
    m.remove_parameter("kcat_ferredoxin_reductase")
    #m.add_parameter("PSII_total", 2.5)
    #m.add_parameter("PSI_total", 2.5)
    m.add_derived(
        name=n.quencher(),
        fn=_quencher,
        args=[
            n.psbs_de(),
            n.vx(),
            n.psbs_pr(),
            n.zx(),
            "gamma0",
            "gamma1",
            "gamma2",
            "gamma3",
        ],
    )
    
    m.add_parameter("kH_Qslope",5e9)
    m.add_variables({
                    "P700FA": 1.506615384275408,            #eq at pfd 800       #"PSItot": 2.5, (in parameter vector of Matuszynska)
                    "P700+FA-": 0.019197449388051676,
                    "P700FA-": 0.028144516332212766,
                    n.b0(): 1.9379789566530539,  # eq at pfd 800
                    n.b1(): 9.786232812526368e-08,
                    n.b2(): 0.5620208537555176
    })
    m.add_derived(n.keq("PCP700"),_keq_pcp700,
                    args=["E^0_PC", "F", "E^0_P700", "RT"]
                    )
    
    m.add_derived(n.keq("FAFd"),_keq_faf_d,
                    args=["E^0_FA", "F", "E^0_Fd", "RT"]
                    )

    m.add_derived(n.b3(), moiety_3, 
                    args=[n.b0(), n.b1(), n.b2(), "PSII_total"]
                    )

    m.add_derived("P700+FA", moiety_3,
                    args=["P700FA-", "P700FA", "P700+FA-", "PSI_total"]
                    )

    m.add_derived("rel_P700+FA",normalize_concentration,
                    args=["P700+FA", "PSI_total"]
                    )

    m.add_derived("rel_P700FA", normalize_concentration,
                    args = ["P700FA", "PSI_total"]
                    )
    m.add_derived("rel_P700FA-", normalize_concentration,
                    args = ["P700FA-", "PSI_total"]
                    )
    m.add_derived("rel_P700+FA-", normalize_concentration,
                    args = ["P700+FA-", "PSI_total"]
                    )
    m.add_derived("rel_P700", normalize_2_concentrations,
                    args=["P700+FA-", "P700+FA", "PSI_total"]
                    )
    m.add_derived("rel_P700+", normalize_2_concentrations,
                    args=["P700+FA-", "P700+FA","PSI_total"]
                    )
    m.add_derived("rel_B0", normalize_concentration,
                    args = [n.b0(), "PSII_total"]
                    )
    m.add_derived("rel_B1", normalize_concentration,
                    args = [n.b1(), "PSII_total"]
                    )
    m.add_derived("rel_B2", normalize_concentration,
                    args = [n.b2(), "PSII_total"]
                    )
    m.add_derived("rel_B3", normalize_concentration,
                    args = [n.b3(), "PSII_total"]
                    )
    m.add_derived(n.fluorescence(), Fluo, 
                    args=[n.quencher(), n.b0(), n.b2(), n.ps2cs(), "k2", "kF", "kH_Qslope", "kH0"]
                    )

    m.add_reaction("toP700FA-", mass_action_22_rev, 
                    stoichiometry={"P700+FA-": -1, "P700FA-": 1, n.pc_ox(): 1}, 
                    args=["P700+FA-", n.pc_red(), n.pc_ox(), "P700FA-", "kPCox", n.keq("PCP700")])

    m.add_reaction("toP700FA_v3", mass_action_22_rev,
                    stoichiometry={"P700FA-": -1, n.fd_ox(): -1, "P700FA": 1},
                    args=["P700FA-", n.fd_ox(), "P700FA", n.fd_red(), "kFdred", n.keq("FAFd")])

    m.add_reaction("toP700+FA", mass_action_22_rev,
                    stoichiometry={"P700+FA-": -1, n.fd_ox(): -1},
                    args=["P700+FA-", n.fd_ox(), "P700+FA", n.fd_red(), "kFdred", n.keq("FAFd")])

    m.add_reaction("toP700FA_v5", mass_action_22_rev,
                    stoichiometry={"P700FA":1, n.pc_ox(): 1},
                    args=["P700+FA", n.pc_red(), "P700FA", n.pc_ox(), "kPCox", n.keq("PCP700")])

    m.add_reaction("PSI", vPS1, 
                    stoichiometry={"P700FA": -1, "P700+FA-": 1},
                    args=["P700FA",n.ps2cs(), n.pfd()])

    m.add_reaction("mehler1", vMehler, 
                    stoichiometry={n.h2o2(): Derived(fn=value, args=["convf"]), "P700FA": 2, "P700FA-": -2},
                    args=["P700FA-", n.o2(chl_lumen), "kMehler"])

    m.add_reaction("mehler2", vMehler, 
                    stoichiometry={n.h2o2(): Derived(fn=value, args=["convf"]), "P700+FA-": -2},
                    args=["P700+FA-", n.o2(chl_lumen), "kMehler"])

    m.add_reaction("B01", mass_action_2s, 
                    stoichiometry={n.b0(): -1, n.b1(): 1},
                    args=[n.b0(), n.ps2cs(), n.pfd()])

    m.add_reaction("B10Q", kquencher,
                    stoichiometry={n.b1(): -1, n.b0(): 1},
                    args=[n.b1(), n.quencher(), "kH_Qslope", "kH0"])

    m.add_reaction("B10F", mass_action_1s,
                    stoichiometry={n.b1(): -1, n.b0(): 1}, 
                    args=[n.b1(), "kF"])

    m.add_reaction("B12",mass_action_1s,
                    stoichiometry={n.b1(): -1, n.b2(): 1, n.h(chl_lumen): Derived(fn=value, args=["bH"])}, #watersplitting occurs on lumenal side and protons will be buffered in the lumen by amino acids
                    args=[n.b1(), "k2"])

    m.add_reaction("B20",mass_action_22_rev,
                    stoichiometry={n.b2(): -1, n.pq_ox(): -0.5, n.b0(): 1}, # PQred is alm
                    args=[n.b2(), n.pq_ox(), n.pq_red(), n.b0(), "kPQred", n.keq(n.pq_red())])

    m.add_reaction("B23",mass_action_2s,
                    stoichiometry={n.b2(): -1}, # "B3" is alm
                    args = [n.b2(), n.ps2cs(), n.pfd()] # kLII = ps2cs * pfd  and  vB23 = B2 * kLII 
    )
    m.add_reaction("B32F",mass_action_1s,
                    stoichiometry={n.b2(): 1}, # "B3": -1 (alm)
                    args=[n.b3(), "kF"])

    m.add_reaction("B32Q",kquencher,
                    stoichiometry={n.b2(): 1}, #"B3": -1 (alm)
                    args=[n.b3(), n.quencher(), "kH_Qslope", "kH0"])
    
    ### b6f ###
    

    m.add_parameter("b6f_content", 1)
    m.add_parameter("max_b6f", 500)
    m.add_parameter("pKreg", 6.5)
    m.add_parameter("psi_reg", 3)
    m.add_parameter("nH_b6f", 3)
    m.remove_reaction("b6f")
    
    """m.add_derived("keq_b6f",fn=_keq_cytb6f,
                    args=["pH_lumen", "F", "E^0_PQ", "E^0_PC", "pH", "RT", "dG_pH"])"""

    m.add_derived("keq_b6f_dyn",fn=k_b6f,
                    args=[n.ph(chl_lumen), "delta_psi", "psi_reg", "pKreg", "b6f_content", "max_b6f", "nH_b6f"])
    
    """m.add_derived("keq_b6f_dyn",fn=k_b6f2,
                    args=["pmf_in_V", "pmf_reg", "b6f_content", "max_b6f"])"""

    m.add_reaction("b6f",fn=vb6f_2024,
                    stoichiometry={n.pc_ox(): -2, n.pq_ox(): 1, n.h(chl_lumen): Derived(fn=four_div_by, args=["bH"])},
                    args=[n.pc_ox(),n.pc_red(),n.pq_ox(),n.pq_red(),"keq_b6f_dyn", "keq_b6f"])
    
    
    ### tracking lumen pH ###
    
    m.remove_derived("pH_lumen")
    m.remove_variable("protons_lumen")
    m.add_variable("pH_lumen", 6.5)
    m.add_derived("protons_lumen", protons_lumen, args=["pH_lumen"])
    
    
    for r in lumen_reactions:
        stoich = m.get_raw_reactions()[r].stoichiometry

        if r == "B12":
            stoich["pH_lumen"] = Derived(fn=neg_one_div, args=["bH"])
        elif r == "b6f":
            stoich["pH_lumen"] = Derived(fn=neg_four_div, args=["bH"])
        elif r == "proton_leak":
            stoich["pH_lumen"] = Derived(fn=one_div, args=["bH"])
        elif r == "atp_synthase":
            stoich["pH_lumen"] = Derived(fn=atp_div, args=["HPR", "bH"])
        else:
            continue
        m.update_reaction(r, stoichiometry=stoich)
    
    ### tracking stroma pH + variability ###
    m.remove_parameter("protons")
    m.remove_parameter("pH")
    m.add_parameter("stroma_buffering", 400)
    m.add_variable("pH", 7.8)
    m.add_derived("protons", protons_stroma, args=["pH"])
    

    """if dynamic_buffering == True:
        m.remove_parameter("stroma_buffering")
        m.add_derived("stroma_buffering", x_multiply_by_four, args=["bH"])"""
    
    for r in stroma_reactions:
        stoich = m.get_raw_reactions()[r].stoichiometry

        if r == "B20":
            stoich["pH"] = Derived(fn=one_div, args=["stroma_buffering"])
        elif r == "b6f":
            stoich["pH"] = Derived(fn=four_div, args=["stroma_buffering"])
        elif r == "atp_synthase":
            stoich["pH"] = Derived(fn=neg_atp_div, args=["HPR","stroma_buffering"])
        elif r == "proton_leak":
            stoich["pH"] = Derived(fn=neg_one_div, args=["stroma_buffering"])
        elif r == n.fnr():
             stoich["pH"] = Derived(fn=two_div, args=["stroma_buffering"])
        elif r == n.gadph():
            stoich["pH"] = Derived(fn=one_div, args=["stroma_buffering"])
        else:
            continue
        
        m.update_reaction(r, stoichiometry=stoich)
        
    """m.update_reaction("proton_leak", rate_leak, args=["protons_lumen", "protons", "kf_proton_leak"])
    m.update_reaction("lhc_protonation", rate_protonation_hill, args=['PsbS (de-protonated)','protons_lumen','kh_lhc_protonation','kf_lhc_protonation','ksat_lhc_protonation'])
    m.update_reaction("violaxanthin_deepoxidase", rate_protonation_hill, args=['Violaxanthin','protons_lumen','kf_violaxanthin_deepoxidase','kh_violaxanthin_deepoxidase','ksat_violaxanthin_deepoxidase'])"""

    ### ATP changes ###
    m.add_variable("ATPactivity", 0)
    m.add_parameters({
            "kActATPase": 0.01,
            "kDeactATPase": 0.002,
            "b": 1.7,
            "pK0E": 5.9,
        })

    m.update_derived("keq_atp_synthase", Keq_ATP, args=["pmf", "DeltaG0_ATP", "Pi_mol", "HPR", "RT"])

    m.add_reaction("vATPactivity", vATPactivity,
                    args=["ATPactivity", n.pfd(), "kActATPase", "kDeactATPase"],
                    stoichiometry={"ATPactivity": 1})

    stoich = m.get_raw_reactions()["atp_synthase"].stoichiometry
    m.update_reaction("atp_synthase",vATPsynthase_mod,
                    stoichiometry=stoich,
                    args=["ATP", "ATPactivity", "ATP_pmf_activity", "kf_atp_synthase", "ADP", "keq_atp_synthase", "convf"])

    """if dynamic_buffering == True:
         m.update_reaction("atp_synthase",vATPsynthase_mod,
                    stoichiometry=stoich,
                    args=["ATP", "ATPactivity", "ATP_pmf_activity", "k_ATPsynthase", "ADP", "keq_atp_synthase", "convf"])"""


    m.add_derived("ATP_pmf_activity",ATP_pmf_activity,
                    args=["pK0E", "b", "pH_lumen", "pH", "F", "RT", "delta_psi"])
    
    
    """m.remove_reaction("ex_atp")
    m.remove_reaction("ex_nadph")

    m.update_parameters({
        n.kf(n.ex_atp()): 0.5,
        n.kf(n.ex_nadph()): 0.5,
    })

    m.add_parameters({
        "k_import_ATP": 0.5,
        "k_import_NADPH": 0.5
        })

    m.add_reaction("vATP_shuttle",reversible_mass_action_1s_1p,
                    stoichiometry={"ATP": 1},
                    args=["ADP", "ATP", "k_import_ATP", n.kf(n.ex_atp())],
    )

    m.add_reaction("vNADPH_shuttle", reversible_mass_action_1s_1p,
                    stoichiometry={"NADPH": 1},
                    args=["NADP", "NADPH", "k_import_NADPH", n.kf(n.ex_nadph())],
    )"""
    
### delta psi and ion channels ###
    m.add_parameters({
        "volts_per_charge": 0.000769481926574965,
        "ClCe_PQ": 15,
        "Cl_leak_PQ": 15,
        "KEA3_ATP_treshold": 0.4,
        "KEA3_pH_reg": 7.86,
        "K_delta_psi_treshold": 0.1,
        "VCCN_delta_psi_treshold": 0.08,
        "k_Cl_leak": 0.1,
        "k_NDH1": 1,
        "k_KEA": 200,
        "perm_K": 1,
        "k_VCCN1": 2,
        "k_ClCe": 0.1,
        "K_total": 100,
        "Cl_total": 80
    })
    
    m.add_derived("deltapH", deltapH, 
                    args=["pH", "pH_lumen", "dG_pH"])
    
    m.add_derived("deltapH_in_volts", initial_delta_psi,
                    args=["pH", "pH_lumen", "R", "F", "T"])
    
    m.add_variable("delta_psi",
                    initial_value=InitialAssignment(fn=initial_delta_psi, args=["pH", "pH_lumen", "R", "F", "T"]))

    m.add_derived("pmf", pmf, 
                    args=["deltapH", "delta_psi", "F"])
    
    m.add_derived("pmf_in_V", pmf_in_V,
                    args=["delta_psi", "pH_lumen", "pH", "RT", "F"])

    """m.update_derived("ATP_pmf_activity",ATP_pmf_activity2,
                    args=["pK0E", "b", "pH_lumen", "pH", "F", "RT", "delta_psi"])"""

    m.update_derived("ATP_pmf_activity",ATP_pmf_activity3,
                    args=["pmf_in_V", "ATPactivity"])

    m.remove_derived("keq_b6f")
    m.add_derived("keq_b6f", Keq_cytb6f,
                    args=["pH_lumen", "pmf", "F", "E^0_PQ","E^0_PC", "RT", "dG_pH"])
    
    updates = {
        "B01": {"delta_psi": Derived(fn=value, args=["volts_per_charge"])},
        "B10F": {"delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])},
        "B10Q": {"delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])},
        "b6f": {"delta_psi": Derived(fn=x_multiply_by_two, args=["volts_per_charge"])},
        "PSI": {"delta_psi": Derived(fn=value, args=["volts_per_charge"])},
        "atp_synthase": {"delta_psi": Derived(fn=atp_multiply, args=["HPR", "volts_per_charge"])},
        "proton_leak": {"delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])}}
    
    for r, delta_update in updates.items():
        stoich = m.get_raw_reactions()[r].stoichiometry
        stoich.update(delta_update)
        m.update_reaction(r, stoichiometry=stoich)
        
    m.add_variable("K_stroma", 
                    initial_value=InitialAssignment(fn=half,args=["K_total"]))
    m.add_variable("Cl_stroma", 
                    initial_value=InitialAssignment(fn=half, args=["Cl_total"]))
    
    m.add_variable("K_lumen", 
                    initial_value=InitialAssignment(fn=half,args=["K_total"]))
    m.add_variable("Cl_lumen", 
                    initial_value=InitialAssignment(fn=half, args=["Cl_total"]))


    """m.add_derived("K_lumen", moiety_1, args=["K_stroma", "K_total"])
    m.add_derived("Cl_lumen", moiety_1, args=["Cl_stroma", "Cl_total"])"""
    
    m.add_derived("total_Cl_2", squared, args=["Cl_total"])
    m.add_derived("total_K_2", squared, args= ["K_total"])
    
    m.add_derived("KEA3_reg", reg_KEA,
                    args=["pH", "ATP", "KEA3_pH_reg", "KEA3_ATP_treshold"])

    m.add_derived("dG_K_ions", DG_K,
                    args=["K_lumen", "K_stroma", "delta_psi", "RT", "F"])

    m.add_derived("Cl_driving_force", Cl_driving_force,
                    args=["delta_psi", "Cl_lumen", "Cl_stroma", "RT", "F"])

    m.add_derived("Keq_NDH1", Keq_NDH1,
                    args=["pmf", "E^0_Fd", "F", "E^0_PQ", "pH", "dG_pH", "RT"])
    
    m.add_reaction("KEA3", vKEA,
                    args=["K_lumen", "pH_lumen", "K_stroma", "k_KEA", "pH", "KEA3_reg", "K_total"],
                    stoichiometry={"K_stroma": -0.032, "K_lumen": 0.25,
                                    "pH_lumen": Derived(fn=one_div, args=["bH"]), "pH": Derived(fn = neg_one_div, args=["stroma_buffering"])}
    )

    m.add_reaction("voltage_K_channel", v_voltage_K_channel,
                    args=["delta_psi", "K_lumen", "K_stroma","dG_K_ions", "perm_K", "K_delta_psi_treshold"],
                    stoichiometry={"K_stroma": 0.032, "K_lumen":-0.25,
                                    "delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])}
    )

    m.add_reaction("VCCN1", vVCCN1,
                    args=["Cl_stroma", "Cl_lumen", "Cl_driving_force", "delta_psi", "k_VCCN1", "VCCN_delta_psi_treshold"],
                    stoichiometry={"Cl_stroma": -0.032, "Cl_lumen": 0.25,
                                   "delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])}
    )

    m.add_reaction("ClCe", vClCe, 
                    args=["Cl_lumen", "Cl_stroma", "k_ClCe", n.pq_ox(), "Cl_driving_force", "ClCe_PQ"],
                    stoichiometry={"Cl_stroma": -0.032, "Cl_lumen": 0.25,
                                   "delta_psi": Derived(fn=x_multiply_by_neg_one, args=["volts_per_charge"])}
    )

    m.add_reaction("Cl_leak", vCl_leak,
                    args=["k_Cl_leak", "Cl_lumen","Cl_stroma", n.pq_ox(),"Cl_leak_PQ","total_Cl_2"],
                    stoichiometry={"Cl_stroma": 0.032, "Cl_lumen": -0.25,
                                   "delta_psi": Derived(fn=value, args=["volts_per_charge"])}
    )

    m.add_reaction("NDH1", vNDH1, 
                    args=["P700+FA-", n.fd_red(),n.pq_ox(),"pH_lumen","k_NDH1"],
                    stoichiometry={ n.fd_ox(): 2, n.pq_ox(): -1, "pH_lumen": Derived(fn=neg_four_div, args=["bH"]), "pH": Derived(fn=four_div, args=["stroma_buffering"]),
                                    "delta_psi": Derived(fn=x_multiply_by_four, args=["volts_per_charge"])}
    )
    """m.add_parameter("kK_leak", 1)
    m.add_reaction("K_leak", vK_leak,
                    args=["kK_leak", "K_lumen", "K_stroma", n.pq_ox(), "Cl_leak_PQ", "total_K_2"], 
                    stoichiometry={"K_stroma": -0.032, "K_lumen": 0.25, "delta_psi": Derived(fn=value, args=["volts_per_charge"])})"""
    if ClCe == "bi":
        m.remove_reaction("ClCe")
        m.add_parameter("ClCe_ATP_threshold", 0.2)
        m.add_derived("ClCe_activation", ClCe_activation, args=["ATP", "ClCe_ATP_threshold"])
        
        m.add_reaction("ClCe_bi", ClCe_bi,
                    args=["Cl_lumen", "Cl_stroma", "k_ClCe", "ClCe_activation",],
                    stoichiometry={"Cl_stroma": -0.032, "Cl_lumen": 0.25,
                                    "delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])}
    )
        m.update_parameters({"k_ClCe": 0.5})

    if ClCe == "antiport":
        m.remove_reaction("ClCe")
        m.remove_parameter("ClCe_PQ")
        m.add_parameter("ClCe_ATP_threshold", 0.2)
        m.add_derived("ClCe_activation", ClCe_activation, args=["ATP", "ClCe_ATP_threshold"])
        
        m.add_reaction("ClCe_CH", ClCe_CH,
                    args=["Cl_lumen", "Cl_stroma","k_ClCe", "ClCe_activation","protons", "protons_lumen"],
                    stoichiometry={"Cl_stroma": 0.032, "Cl_lumen": -0.25,
                                    "pH_lumen": Derived(fn=neg_one_div, args=["bH"]), "pH": Derived(fn=one_div, args=["stroma_buffering"])}
    )
        

    if photorespiration == True:

        m.remove_reaction(n.rubisco_carboxylase())
        m.add_parameter(n.o2(), 0.256)
        m.add_parameter("km_rubisco_o2", 0.25)
        m.add_variable("pgo", 0)
        m.add_parameters({
            #n.km(n.rubisco_carboxylase(), n.co2()): 0.0107,
            #n.km(n.rubisco_carboxylase(), n.rubp()): 0.02,
            #n.kcat(n.rubisco_carboxylase()): 0.34 * 8, 
            n.e0(n.rubisco_carboxylase()): 1.0,
            #n.ki(n.rubisco_carboxylase(), n.pga()): 0.04,
            #n.ki(n.rubisco_carboxylase(), n.fbp()): 0.04,
            #n.ki(n.rubisco_carboxylase(), n.sbp()): 0.075,
            #n.ki(n.rubisco_carboxylase(), n.pi()): 0.9,
            #n.ki(n.rubisco_carboxylase(), n.nadph()): 0.07

        })

        m.add_reaction(
                name=n.rubisco_carboxylase(),
                fn=_rate_poolman_5i,
                stoichiometry=filter_stoichiometry(
                    m,
                    {
                        n.rubp(): -1.0,
                        n.pga(): 2.0,
                        n.co2(): -1,

                    },
                ),
                args=[
                    n.rubp(),
                    n.pga(),
                    n.co2(),
                    n.o2(),
                    n.vmax(n.rubisco_carboxylase()),
                    n.km(n.rubisco_carboxylase(), n.rubp()),
                    n.km(n.rubisco_carboxylase(), n.co2()),
                    "km_rubisco_o2",
                    n.ki(n.rubisco_carboxylase(), n.pga()),
                    n.fbp(),
                    n.ki(n.rubisco_carboxylase(), n.fbp()),
                    n.sbp(),
                    n.ki(n.rubisco_carboxylase(), n.sbp()),
                    n.pi(),
                    n.ki(n.rubisco_carboxylase(), n.pi()),
                    n.nadph(),
                    n.ki(n.rubisco_carboxylase(), n.nadph()),
                ],
            )

        m.add_derived("vmax_o2", vmax_o, args=[n.vmax(n.rubisco_carboxylase())])

        m.add_reaction(
                name=n.rubisco_oxygenase(),
                fn=_rate_poolman_o2,
                stoichiometry=filter_stoichiometry(
                    m,
                    {
                        n.rubp(): -1.0,
                        n.pga(): 1.0,
                        n.o2(): -1,
                        "pgo": 1,
                    },
                ),
                args=[
                    n.rubp(),
                    n.pga(),
                    n.co2(),
                    n.o2(),
                    "vmax_o2",
                    n.km(n.rubisco_carboxylase(), n.rubp()),
                    n.km(n.rubisco_carboxylase(), n.co2()),
                    "km_rubisco_o2",
                    n.ki(n.rubisco_carboxylase(), n.pga()),
                    n.fbp(),
                    n.ki(n.rubisco_carboxylase(), n.fbp()),
                    n.sbp(),
                    n.ki(n.rubisco_carboxylase(), n.sbp()),
                    n.pi(),
                    n.ki(n.rubisco_carboxylase(), n.pi()),
                    n.nadph(),
                    n.ki(n.rubisco_carboxylase(), n.nadph()),
                ],
            )

        m.add_parameter("k_pr", 0.05)          # s^-1, tau ~ 20 s
        m.add_parameter("km_pr_atp", 0.05)     # mM
        m.add_parameter("km_pr_nadph", 0.05)
        m.add_reaction("respiration", lumped_photorespiration,
                    stoichiometry={"pgo":-1,
                                    "ATP":-1,
                                    "NADPH":-0.5,
                                    n.pga():0.5,},
                        args=["k_pr", "pgo", "ATP", "NADPH", "km_pr_atp", "km_pr_nadph"])
    m.update_variables({
                    "pH":7.2,
                    "pH_lumen":6.8,
                    })
    
    m.update_parameters({
                    "ClCe_PQ": 15.87880046767565,
                    "Cl_leak_PQ": 14.92901445507139,
                    "K_delta_psi_treshold": 0.081468073076241584,
                    "VCCN_delta_psi_treshold": 0.080009009793326773,
                    "k_Cl_leak": 25,
                    "k_NDH1": 1,#7.447430768265866,
                    "perm_K": 1.6,
                    "k_VCCN1": 0.5,
                    "k_ClCe": 0.5,

                    "Cl_total": 50,
                    "KEA3_pH_reg": 7.69,
                    "KEA3_ATP_treshold": 0.26274793681796166,
                    "k_KEA": 90,
                    "pKreg": 7,
                    "kActATPase": 0.001,


                    "gamma0": 0.06260060801266355,
                    "gamma1": 0.4053583123566203,
                    "gamma2": 0.7040758738825374,
                    "gamma3": 0.07834807781016208,
                    #"kH": 500000000.0,
                    #"kH0": 5e8,
                    #"kH_Qslope": 3e10,
                    "ksat_violaxanthin_deepoxidase": 6.1935954078503974,
                    "kf_violaxanthin_deepoxidase": 0.0006091912188339879,
                    "kf_zeaxanthin_epoxidase": 0.000106261953934132,
                    "ksat_lhc_protonation": 6.2539066418842256,
                    "kf_lhc_deprotonation": 0.015892570403695704,
                    "kf_lhc_protonation": 0.15837051384170664,
                    "pK0E": 5.960025833706074,
                    "b": 1.8688304401249532,
                    "K_total": 60,
                    "Cl_total": 50,
                    n.kh(n.violaxanthin_deepoxidase()): 4,
                    n.kh(n.lhc_protonation()): 10,
                    n.co2(): 0.0136,
                    n.kf(n.ferredoxin_thioredoxin_reductase()):0.8,
                    })
    
    return m
