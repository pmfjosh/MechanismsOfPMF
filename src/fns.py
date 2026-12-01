from functools import partial
import numpy as np
import pandas as pd
from mxlpy import Derived, Simulator, make_protocol
from mxlpy.integrators import Native
from mxlbricks import get_saadat2021 as get_model
from mxlbricks import names as n
from fullmodelupdate4 import build_full_model


def load_NPQ(path="data/NPQ_Assimilation_LL-FDL.xlsx", sheet="NPQ_fastFL_LL5", run_cols=slice(1, 7)):
    df = pd.read_excel(path, sheet_name=sheet)
    runs = df.iloc[:, run_cols]
    mean = runs.mean(axis=1).to_numpy() # mean for each timepoint
    sem = smoothed_sem(runs, window=3) # sem for each timepoint
    return mean, sem

def load_gas():
    df = pd.read_excel("data/NPQ_Assimilation_LL-FDL.xlsx", sheet_name="CO2_assimilation_LL2")
    df = df.dropna(subset=df.columns[1:6], how="all")      # rows without any replicate
    df = df.dropna(subset=[df.columns[0]])      
    t = df.iloc[:, 0].to_numpy(dtype=float) * 60          # minutes -> seconds
    runs = df.iloc[:, 1:6]
    mean = runs.mean(axis=1).to_numpy()
    sem = np.asarray(smoothed_sem(runs, window=3), dtype=float)
    return mean, sem, t

# loading ecs data from 3rd phase of measurement protocol; only one measurement availabe
def load_ecs(start=13350, stop=15200, i_on=11891 , fs=31.17):
    df = pd.read_excel(r"data/thekladata.xlsx", sheet_name="Table S14") #load in our data from Theklas SI file
    df = df.iloc[5:, 3]
    data = df()[start:stop].to_numpy(dtype=float)
    t = 500 + (np.arange(start, stop) - i_on) / fs             
    sigma = np.std(np.diff(data)) / np.sqrt(2)
    return data, np.full(len(data), sigma), t

def rmse(predictions, targets):
    predictions = pd.Series(predictions)
    targets = pd.Series(targets)
    return (np.sqrt(((targets.reset_index(drop=True) - predictions.reset_index(drop=True)) ** 2).mean()))  /(max(targets)-min(targets))

def calc_ass(vc: float, co2: float):
    """Calculate carbon assimilation based on the min-W approach, as introduced by Farquhar, von Caemmerer and Berry in 1980 and "reevaluated" by Lochoki and McGrath in 2025 (https://doi.org/10.1101/2025.03.11.642611).

    Args:
        vc (float): Rubisco carboxylation rate [µmol m-2 s-1]
        gammastar (float): CO2 compensation point in the absence of non-photorespiratory CO2 release [µbar]
        r_light (float): Rate of non-photorespiratory CO2 release in the light [µmol m-2 s-1]
        co2 (float): CO2 partial pressure [µbar]

    Returns:
        float: Net carbon assimilation rate [µmol m-2 s-1]
    """
    vc2 = vc * 1e3 * 0.0112 # to umol and m-2
    pco2= co2 / (3.4e-5) # mM to ubar with Henrys law solubility constant
    return vc2 * (1 - (38.6 / pco2)) - 1

def calc_pam_vals(
    fluo_result: pd.Series, protocol: pd.DataFrame, pfd_str: str = "PPFD", sat_pulse: float = 2000
) -> tuple[pd.Series, pd.Series]:
    """Calculate PAM values from fluorescence data.

    Use the fluorescence data from a PAM protocol to calculate Fm, NPQ. To find the Fm values, the protocol used for simulation is seperated into ranges between each saturating pulse. Then the maximum fluorescence value within each range is taken as Fm. Thes are then used to calculate NPQ.

    Args:
        fluo_result (pd.Series): Fluorescence data as a pd.Series from mxlpy simulation.
        protocol (pd.DataFrame): PAM protocol used for simulation. Created using make_protocol from mxlpy.
        pfd_str (str): The name of the PPFD parameter in the protocol.
        sat_pulse (float, optional): The threshold for saturating pulse in the protocol. Defaults to 2000.

    Returns:
        tuple[pd.Series, pd.Series]: Fm and NPQ as pd.Series
    """    
    
    peaks = protocol[protocol[pfd_str] >= sat_pulse].copy()
    peaks.index = peaks.index.total_seconds()
    peaks = peaks.reset_index()
    
    Fm = {
        "start": [],
        "end": [],
        "time": [],
        "value": []
    }

    for idx, (time, _) in peaks.iterrows():
        if idx == 0:
            start_time = 0
        else:
            start_time = time - (time - peaks["Timedelta"].iloc[idx - 1]) / 2
            
        if idx == len(peaks) - 1:
            end_time = fluo_result.index[-1]
        else:
            end_time = time + (peaks["Timedelta"].iloc[idx + 1] - time) / 2
            
        Fm["start"].append(start_time)
        Fm["end"].append(end_time)
        Fm_slice = fluo_result.loc[start_time:end_time]
        Fm["time"].append(Fm_slice.idxmax())
        Fm["value"].append(Fm_slice.max())
        
    Fm = pd.DataFrame(Fm).set_index("time")
    Fm = Fm["value"]
    Fm.name = "Flourescence Peaks (Fm)"
    
    # Calculate NPQ
    NPQ = (Fm.iloc[0] - Fm) / Fm if len(Fm) > 0 else pd.Series(dtype=float)
    NPQ.name = "Non-Photochemical Quenching (NPQ)"
    return Fm, NPQ

# function for calculating standard error of the mean from smoothed variance
def smoothed_sem(runs, window=5):  # window= number of neighboring points to average over
    var = runs.var(axis=1, ddof=1)
    var_s = var.rolling(window, center=True, min_periods=1).mean() # smoothing of variances by taking the mean in the window
    n = runs.count(axis=1) # number of runs per point (handles NaN)
    return np.sqrt(var_s / n).to_numpy() # calculate SEM from smoothed variance and number of runs at each point

def simulate_npq(params, protocol):
    m = build_full_model(get_model())
    m.update_parameters(params)
    s = Simulator(m, integrator=partial(Native, atol=1e-10, rtol=1e-8, nmax=20000, reuse_jacobian=True))
    s.simulate_protocol(protocol, time_points_per_step=1000)
    c, v = s.get_result().unwrap_or_err()
    Fm, NPQ = calc_pam_vals(c["Fluo"] / max(c["Fluo"]), protocol,
                            pfd_str="PPFD", sat_pulse=4000)
    return np.asarray(NPQ)

def simulate_npq1(params, protocol):
    m = build_full_model(get_model())
    m.update_parameters(params)
    s = Simulator(m, integrator=partial(Native, atol=1e-10, rtol=1e-8, nmax=20000, reuse_jacobian=True))
    s.simulate_protocol(protocol, time_points_per_step=1000)
    c, v = s.get_result().unwrap_or_err()
    Fm, NPQ = calc_pam_vals(c["Fluo"] / max(c["Fluo"]), protocol,
                            pfd_str="PPFD", sat_pulse=4000)
    return c,v

def simulate_ecs(params, protocol):
    m = build_full_model(get_model())
    m.update_parameters(params)
    s = Simulator(m, integrator=partial(Native, atol=1e-10, rtol=1e-8, nmax=20000, reuse_jacobian=True))
    s.simulate_protocol(protocol, time_points_per_step=1000)
    c_ecs, v_ecs = s.get_result().unwrap_or_err()
    return c_ecs, v_ecs

def simulate_assimilation(params, protocol):
    m = build_full_model(get_model())
    m.update_parameters(params)
    m.add_derived("Assimilation", calc_ass, args=[n.rubisco_carboxylase(), n.co2()])
    s = Simulator(m, integrator=partial(Native, atol=1e-10, rtol=1e-8, nmax=20000, reuse_jacobian=True))
    s.simulate_protocol(protocol, time_points_per_step=1000)
    c_gas, v_gas = s.get_result().unwrap_or_err()
    return c_gas, v_gas

# NPQ protocol
def create_protocol(relax_light, relax_duration, actinic_light, actinic_duration, SP_duration, SP_light):
    protocol = make_protocol(
    [(SP_duration,{"PPFD": SP_light}), (79.4, {"PPFD": relax_light})]+
    [(SP_duration,{"PPFD": SP_light}), (relax_duration, {"PPFD": relax_light})]*5+
        ([(SP_duration,{"PPFD": SP_light}), (actinic_duration, {"PPFD": actinic_light})]*2 + 
        [(SP_duration,{"PPFD": SP_light}), (19.8, {"PPFD": relax_light})]*4+
        [(SP_duration,{"PPFD": SP_light}), (relax_duration, {"PPFD": relax_light})]*4)*4+
        [(SP_duration,{"PPFD": SP_light}), (relax_duration, {"PPFD": 1})]*9
)
    return protocol
protocol = create_protocol(90, 39.8, 900, 29.6, 0.4, 4000 )

# ECS protocol
def create_ecs_protocol(dark_duration, relax_light, relax_duration, actinic_light, actinic_duration, darkness_light):
    protocol = make_protocol(
        [(240, {"PPFD": relax_light})]+
        ([(actinic_duration,{"PPFD": actinic_light}), (relax_duration, {"PPFD": relax_light}),
        (dark_duration, {"PPFD": darkness_light}), (relax_duration, {"PPFD": relax_light})])*4+
        [(220,{"PPFD": relax_light})])
    return protocol
ecs_protocol = create_ecs_protocol(30,90, 20, 900, 60, 0)

# Gas-exchange protocol
def create_gas_protocol(relax_light, relax_duration, actinic_light, actinic_duration):
    protocol = make_protocol([(30, {"PPFD": 1})]+[(actinic_duration, {"PPFD": actinic_light})]+
        [(relax_duration, {"PPFD": relax_light})]+[(302, {"PPFD": 1})])
    return protocol
gas_prot = create_gas_protocol(90, 568, 900, 568)

# dict with the data and simulation function, protocol and minimum uncertainity
DATASETS = {
    "npq": dict(
        load=load_NPQ,
        simulate=simulate_npq,
        protocol=create_protocol(90, 39.8, 900, 29.6, 0.4, 4000),
        sem_floor=0.01,
    ),
    
    "ecs": dict(
        load=load_ecs,
        simulate=simulate_ecs,
        protocol=create_ecs_protocol(30, 90, 20, 900, 60, 1), 
        sem_floor=0.0,
    ),

    "gas": dict(
        load=load_gas,   
        simulate=simulate_assimilation,
        protocol=create_gas_protocol(90, 568, 900, 568),
        sem_floor=0.09,
    ),
}