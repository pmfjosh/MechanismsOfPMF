from mxlpy import Derived, Model, InitialAssignment
from mxlbricks import names as n
from mxlbricks.fns import mass_action_1s, mass_action_2s, moiety_1, value
import numpy as np
from typing import cast
from scipy.special import expit
from mxlbricks.utils import filter_stoichiometry


def moiety_3(c1, c2, c3, total):
    c4 = total - c1 - c2 - c3
    return c4

def squared(x):
    return x**2

def neg_value(x):
    return -x

def value(x):
    return x

def x_multiply_by_two(x):
    return 2*x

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

def half(x):
    return x/2

def normalize_concentration(concentration, total):
        return concentration / total

def normalize_2_concentrations(c1, c2, total):
        return (c1 + c2) / total

def reversible_mass_action_1s_1p(s, p, kf, kb):
    return kf*s - kb*p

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

def four_div_by(x: float) -> float:
        return 4.0 / x

def k_b6f(pH, pKreg, b6f_content, max_b6f, nH):
        pHmod = 1 / (1 + 10 ** (nH * (pKreg - pH)))
        return pHmod * b6f_content * max_b6f

def vb6f_2024(PC, PCred, PQ, PQred, k_b6f, Keq):
     return k_b6f * (PQred * PC**2 - PQ * PCred**2 / Keq)


def rate_leak(protons_lumen, protons, k_leak):
    return k_leak * (protons_lumen - protons)


def protons_lumen(pH_lumen: float) -> float:
        return (10**(-pH_lumen))/2.5e-4

def protons_stroma(pH_stroma:float):
    return (10**(-pH_stroma))/3.2e-5

def _rate_leak(protons_lumen: float, ph_stroma: float, k_leak: float) -> float:
    return k_leak * (protons_lumen - (ph_stroma))

def vATPsynthase_mod(ATP, ATP_activity, ATP_pmf_activity, k_ATPsynthase, ADP, Keq_ATP, convf):
    return ATP_activity * ATP_pmf_activity * k_ATPsynthase * (ADP / convf - ATP / convf /Keq_ATP)

# assimulo version
"""def vATPactivity(ATPactivity: float, light: float,  kActATPase: float,  kDeactATPase: float) -> float:
    switch = light > 0. 
    v = kActATPase * switch * (1 - ATPactivity) - kDeactATPase * (1-switch) * ATPactivity
    return v"""

# native RADAU, because native cannot use if conditions
def vATPactivity(ATPactivity: float, light: float, kActATPase: float, kDeactATPase: float) -> float:
    return (kActATPase * (1 - ATPactivity) / (1 + np.exp(-(light - 5) / 0.05))
            - kDeactATPase * ATPactivity / (1 + np.exp((light - 5) / 0.05)))

def ATP_pmf_activity(pmf_in_v, ATPactivity):
    f_red = 1 / (1 + np.exp(-(pmf_in_v*1000 - 140) / 12))
    f_ox  = 1 / (1 + np.exp(-(pmf_in_v*1000 - 200)  / 12))
    return ATPactivity * f_red + (1 - ATPactivity) * f_ox

def deltapH(pH, pH_lumen, dG):
    return dG * (pH - pH_lumen)

def pmf(deltapH, delta_psi, F):
    return F * delta_psi + deltapH

def pmf_in_V(delta_psi, pH_lumen, pH, RT, F):
    return delta_psi-np.log(10)*((RT)/F)*(pH_lumen-pH)

def initial_delta_psi(pH: float, pH_lumen: float, R: float, F: float, T: float) -> float:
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

def reg_KEA(pH, ATP, KEA3_pH_reg, KEA3_ATP_treshold):
    """pH_inhib = 0.9 * expit(-(pH - KEA3_pH_reg) / 0.001) # Assimulo version
    ATP_inhib = (1-0.1)/(1+np.exp((KEA3_ATP_treshold-ATP)/0.01)) # Assimulo version
    return pH_inhib * ATP_inhib"""
    return ((1 - 0.1) / (1 + np.exp((pH - KEA3_pH_reg) / 0.001))
            * (1 - 0.1) / (1 + np.exp((KEA3_ATP_treshold - ATP) / 0.01)))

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
    v_K = perm_K * DG_K * voltage_dependence * (Klumen/Kstroma) 
    return v_K

def vVCCN1(Cl_stroma, Cl_lumen, Cl_driving_force,delta_psi_ions, k_VCCN1, VCCN_delta_psi_treshold):
    voltage_gate = ((1-0.1)/(1+np.exp(-(delta_psi_ions-VCCN_delta_psi_treshold)/0.001)))
    return voltage_gate*k_VCCN1*Cl_driving_force*(Cl_stroma/Cl_lumen)

def ClCe_activation(ATP, ClCe_ATP_threshold):
    return (1-0.1)/(1+np.exp((ATP-ClCe_ATP_threshold)/0.01))

def ClCe_bi(Cl_lumen, Cl_stroma, kClCe, activation): 
    vClCe = kClCe*(Cl_stroma-Cl_lumen) * activation 
    return vClCe      

def vCl_leak(kCl_leak, Cl_lumen, Cl_stroma, PQ, Cl_leak_PQ, total_div):
    activation = (1-0.1)/(1+np.exp(-(PQ-Cl_leak_PQ)/0.1))
    vCl_leak = kCl_leak* ((Cl_lumen-Cl_stroma)**2)/(total_div) * activation
    return vCl_leak

def vNDH1(A1, Fdred, PQ, pHlumen, kNDH1):
    return kNDH1 * ((Fdred ** 2) * PQ) * ((1-0.1)/(1+np.exp(-((A1-0.02)/0.01))))*(10**(pHlumen-6.5)/(10**(pHlumen-6.5)+0.5))
     
def _quencher(Psbs, Vx, Psbsp, Zx, y0, y1, y2, y3):
    """co-operative 4-state quenching mechanism
    gamma0: slow quenching of (Vx - protonation)
    gamma1: fast quenching (Vx + protonation)
    gamma2: fastest possible quenching (Zx + protonation)
    gamma3: slow quenching of Zx present (Zx - protonation)
    """
    return y0 * Vx * Psbs + y1 * Vx * Psbsp + y2 * Zx * Psbsp + y3 * Zx * Psbs

def build_full_model( m: Model, *, chl_lumen: str = "_lumen",
    lumen_reactions: list = ["B12", "b6f", "proton_leak", "atp_synthase"],
    stroma_reactions: list = ["B20", "b6f","atp_synthase", "proton_leak", ],
) -> Model:
    """
    Changes:
    1. PSII + PSI dynamics
    2. b6f module photosynthetic control
    3. ATP synthase
    4. tracking pH and variable stroma
    3. delta psi and ion channels
    """
    
####### dynamic PSII and PSI #######        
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
    m.add_derived(name=n.quencher(), 
                  fn=_quencher, 
                  args=[n.psbs_de(), n.vx(), n.psbs_pr(), n.zx(), "gamma0", "gamma1", "gamma2", "gamma3"])
    
    m.add_parameter("kH_Qslope",5e9)
    m.add_variables({
                    "P700FA": 1.506615384275408,
                    "P700+FA-": 0.019197449388051676,
                    "P700FA-": 0.028144516332212766,
                    n.b0(): 1.9379789566530539,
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
                    stoichiometry={n.b1(): -1, n.b2(): 1, n.h(chl_lumen): Derived(fn=value, args=["bH"])},
                    args=[n.b1(), "k2"])

    m.add_reaction("B20",mass_action_22_rev,
                    stoichiometry={n.b2(): -1, n.pq_ox(): -0.5, n.b0(): 1},
                    args=[n.b2(), n.pq_ox(), n.pq_red(), n.b0(), "kPQred", n.keq(n.pq_red())])

    m.add_reaction("B23",mass_action_2s,
                    stoichiometry={n.b2(): -1},
                    args = [n.b2(), n.ps2cs(), n.pfd()]
    )
    m.add_reaction("B32F",mass_action_1s,
                    stoichiometry={n.b2(): 1},
                    args=[n.b3(), "kF"])

    m.add_reaction("B32Q",kquencher,
                    stoichiometry={n.b2(): 1},
                    args=[n.b3(), n.quencher(), "kH_Qslope", "kH0"])


####### b6f photosynthetic control #######

    m.add_parameter("b6f_content", 1)
    m.add_parameter("max_b6f", 500)
    m.add_parameter("pKreg", 6.5)
    m.add_parameter("psi_reg", 3)
    m.add_parameter("nH_b6f", 3)
    m.remove_reaction("b6f")

    m.add_derived("keq_b6f_dyn",fn=k_b6f,
                    args=[n.ph(chl_lumen), "delta_psi", "psi_reg", "pKreg", "b6f_content", "max_b6f", "nH_b6f"])
    
    m.add_reaction("b6f",fn=vb6f_2024,
                    stoichiometry={n.pc_ox(): -2, n.pq_ox(): 1, n.h(chl_lumen): Derived(fn=four_div_by, args=["bH"])},
                    args=[n.pc_ox(),n.pc_red(),n.pq_ox(),n.pq_red(),"keq_b6f_dyn", "keq_b6f"])


### pH ###

####### pH lumen as state variable #######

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

    
####### dynamic pH stroma and state varibale #######

    m.remove_parameter("protons")
    m.remove_parameter("pH")
    m.add_parameter("stroma_buffering", 400)
    m.add_variable("pH", 7.8)
    m.add_derived("protons", protons_stroma, args=["pH"])
    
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
        else:
            continue
        
        m.update_reaction(r, stoichiometry=stoich)


####### delta psi #######

    m.add_parameter("volts_per_charge", 0.000769481926574965)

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

    m.update_derived("ATP_pmf_activity",ATP_pmf_activity,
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


####### ATP synthase #######

    m.add_variable("ATPactivity", 0)
    m.add_parameters({
            "kActATPase": 0.01,
            "kDeactATPase": 0.002,
                    })

    m.update_derived("keq_atp_synthase", Keq_ATP, args=["pmf", "DeltaG0_ATP", "Pi_mol", "HPR", "RT"])

    stoich = m.get_raw_reactions()["atp_synthase"].stoichiometry
    m.update_reaction("atp_synthase",vATPsynthase_mod,
                    stoichiometry=stoich,
                    args=["ATP", "ATPactivity", "ATP_pmf_activity", "kf_atp_synthase", "ADP", "keq_atp_synthase", "convf"])
    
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


####### ion channels #######

    m.add_parameters({
        "ClCe_ATP_threshold": 0.2,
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

    m.add_variable("K_stroma", 
                    initial_value=InitialAssignment(fn=half,args=["K_total"]))
    m.add_variable("Cl_stroma", 
                    initial_value=InitialAssignment(fn=half, args=["Cl_total"]))
    
    m.add_variable("K_lumen", 
                    initial_value=InitialAssignment(fn=half,args=["K_total"]))
    m.add_variable("Cl_lumen", 
                    initial_value=InitialAssignment(fn=half, args=["Cl_total"]))
    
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

    m.add_derived("ClCe_activation", ClCe_activation, args=["ATP", "ClCe_ATP_threshold"])
        
    m.add_reaction("ClCe_bi", ClCe_bi,
                    args=["Cl_lumen", "Cl_stroma", "k_ClCe", "ClCe_activation",],
                    stoichiometry={"Cl_stroma": -0.032, "Cl_lumen": 0.25,
                                    "delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])})
    m.add_reaction("KEA3", vKEA,
                    args=["K_lumen", "pH_lumen", "K_stroma", "k_KEA", "pH", "KEA3_reg", "K_total"],
                    stoichiometry={"K_stroma": -0.032, "K_lumen": 0.25,
                                    "pH_lumen": Derived(fn=one_div, args=["bH"]), "pH": Derived(fn = neg_one_div, args=["stroma_buffering"])})

    m.add_reaction("voltage_K_channel", v_voltage_K_channel,
                    args=["delta_psi", "K_lumen", "K_stroma","dG_K_ions", "perm_K", "K_delta_psi_treshold"],
                    stoichiometry={"K_stroma": 0.032, "K_lumen":-0.25,
                                    "delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])})

    m.add_reaction("VCCN1", vVCCN1,
                    args=["Cl_stroma", "Cl_lumen", "Cl_driving_force", "delta_psi", "k_VCCN1", "VCCN_delta_psi_treshold"],
                    stoichiometry={"Cl_stroma": -0.032, "Cl_lumen": 0.25,
                                   "delta_psi": Derived(fn=neg_value, args=["volts_per_charge"])})

    m.add_reaction("Cl_leak", vCl_leak,
                    args=["k_Cl_leak", "Cl_lumen","Cl_stroma", n.pq_ox(),"Cl_leak_PQ","total_Cl_2"],
                    stoichiometry={"Cl_stroma": 0.032, "Cl_lumen": -0.25,
                                   "delta_psi": Derived(fn=value, args=["volts_per_charge"])})

    m.add_reaction("NDH1", vNDH1, 
                    args=["P700+FA-", n.fd_red(),n.pq_ox(),"pH_lumen","k_NDH1"],
                    stoichiometry={ n.fd_ox(): 2, n.pq_ox(): -1, "pH_lumen": Derived(fn=neg_four_div, args=["bH"]), "pH": Derived(fn=four_div, args=["stroma_buffering"]),
                                    "delta_psi": Derived(fn=x_multiply_by_four, args=["volts_per_charge"])})

    
####### pH dependent proton leak #######

    m.update_reaction("proton_leak", _rate_leak,
                    args=["pH", "pH_lumen", n.kf(n.proton_leak())] )


####### Trx oxidation through lumped 2 Cys Prx #######

    m.add_parameter("k2_tr_inactivation", 0.2)

    m.add_reaction("tr_inactivation2", mass_action_1s,
                stoichiometry={n.tr_ox(): 1, n.h2o2():Derived(fn=value, args=["convf"]),},
                args=["k2_tr_inactivation", n.tr_red()])
    
    m.update_variables({
                    "pH":7.0,
                    "pH_lumen":7.0,
                    "E_inactive": 5.5
                    })
    
    m.update_parameters({
                    ### fitted ###
                    "ClCe_ATP_threshold": 0.03579108969908465,
                    "Cl_leak_PQ": 6.608783590012575,
                    "K_delta_psi_treshold": 0.05258895420674445,
                    "VCCN_delta_psi_treshold": 0.00439673131226261,
                    "k_Cl_leak": 3.2837472585168563,
                    "k_NDH1": 6.96786202107322,
                    "perm_K": 5.69147670526036,
                    "k_VCCN1": 3.0126186189691166,
                    "k_ClCe": 0.9999999976974149,
                    "KEA3_pH_reg": 7.622577408803283,
                    "k_KEA": 17.85983386317679,
                    "pKreg": 6.300000014506286,
                    "kActATPase": 0.001195947563393343,
                    "kDeactATPase": 0.00010000000023025853,
                    "gamma0": 0.06772844818691787,
                    "gamma1": 0.9431736012638227,
                    "gamma2": 3.9398187155654516,
                    "gamma3": 3.412129501204574,
                    "ksat_violaxanthin_deepoxidase": 6.400954858242011,
                    "kf_violaxanthin_deepoxidase": 0.0001338940152982802,
                    "kf_zeaxanthin_epoxidase": 0.0005967925200153721,
                    "ksat_lhc_protonation": 5.500194219485465,
                    "kf_lhc_deprotonation": 0.07561493195621682,
                    "kf_lhc_protonation": 0.33455895399608004,
                    "K_total": 68.96683444187208,
                    "Cl_total": 15.650052828899517,
                    "kh_violaxanthin_deepoxidase": 19.88590997548734,
                    "kh_lhc_protonation": 2.1591761670435976,
                    "kf_ferredoxin_thioredoxin_reductase": 0.13074594468232667,
                    "k2_tr_inactivation": 0.023756653189262334,
                    "kf_tr_activation": 0.003652397184742945,
                    "kf_tr_inactivation": 0.01177657878937356,

                    ### fixed ones ###
                    "max_b6f": 300,
                    "KEA3_ATP_treshold": 0.01,
                    "bH": 200,
                    "stroma_buffering": 500,
                    n.co2(): 0.0136,
                    })

    return m
