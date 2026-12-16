import numpy as np
from VehicleModel4Wh import Vehicle
from Instances.Quad.base import Golf, GOLFTYRE
currveh = Golf()
currtire = GOLFTYRE()
instance = Vehicle(
    np.array([1084.35551465, 303.37308545, 1385.75176924]), #r_A -  Top of the Kingpin
    np.array([1082.42296708, 382.26136941, 1037.47911517]), # Tierod Outer Ball Joint
    np.array([1121.83898550, 166.43564859, 1024.86036549]), # Tierod Inner Ball Joint
    np.array([1000.88233374, 491.05331741, 953.51069854]), # Wheel Center
    np.array([993.99814105, 417.69948426, 891.33620992]), # Bottom of the Kingpin
    r_La = np.array([903.99813128, 123.22903515, 910.58545596]), # Lower A-Arm Bush Front
    r_Lb = np.array([1083.99813128, 123.22903317, 910.58545380]), # Lower A-Arm Bush Rear
    r_strut= np.array([1013.35442248, 364.05282634, 987.92642490]), # Strut bottom Mount
    GVW = 1063,
    b = 739.96,
    CG_height = 324.41,# CG height from the wheel centre
    slr = currveh.slr,
    dlr = currveh.dlr,
    initial_camber = currveh.initial_camber,
    toe_in = currveh.toe_in,
    twf = currveh.twf,
    twr= currveh.twr,
    wb = currveh.wb,
    wheel_rate_f = currveh.wr_front,
    wheel_rate_r = currveh.wr_rear,
    tire_stiffness_f = currveh.tire_stiffness_front,
    tire_stiffness_r = currveh.tire_stiffness_rear,
    pinion = currveh.pinion,
    tirep = currveh.tirep,
    dila = currveh.dila,
    assumed_rack_stroke = currveh.assumed_rack_stroke,
    linkage_effort = currveh.linkage_effort,
    tiredata = currtire.tiredata,
    CF_Loads = currtire.CF_Loads,
    CF_Stiffnessrad = currtire.CF_Stiffnessrad,
    CF_pneumatictrail = currtire.pneumatictrail
)