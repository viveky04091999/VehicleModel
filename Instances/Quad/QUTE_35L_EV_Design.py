import numpy as np
from VehicleModel4Wh import Vehicle
from Instances.Quad.base import QUTE, MRF12080R1274F
currveh = QUTE()
currtire = MRF12080R1274F()
instance = Vehicle(
    np.array([1047.18, 424.19, 1278.59]), # Upper Ball Joint (UBJ), Top Strut Mount for MacPherson.
    np.array([970.32, 413.43, 1310.96]), # OBJ of Tie Rod to make AB as Steering Arm.
    np.array([1130.93, 20.67, 1316.84]), # IBJ of Tie Rod (Rack Vector Definition point) to make BC as Tie Rod.
    np.array([995.03, 570.00, 999.39]), # Wheel Centre.
    np.array([987.59, 500.68, 962.99]), # Lower Ball Joint (LBJ) to make KA as Kingpin Axis.
    r_La = np.array([1322.29, 515.20, 965.00]), # LCA Bush Outside
    r_Lb = np.array([1322.30, 262.79, 965.00]), # LCA Bush Inside
    r_Ua = np.array([1240.14, 401.44, 1283.86]), # UCA Bush Inside
    r_Ub = np.array([1240.14, 497.44, 1283.86]), # UCA Bush Outside
    GVW = 1073.67,
    b = 721.05,
    CG_height = 395.12,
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