import numpy as np
from VehicleModel4Wh import Vehicle
from Instances.Quad.base import Hilux, MRF13570R1269S
currveh = Hilux()
currtire = MRF13570R1269S()
instance = Vehicle(
    np.array([1047.51, 424.19, 1271.36]),# ra UCA _OBJ
    np.array([970.68, 413.41, 1303.77]),
    np.array([1130.93, 20.67, 1316.84]),
    np.array([995.16, 570.00, 992.20]),
    np.array([987.72, 500.68, 955.80]),#rk LCA_OBJ
    r_La = np.array([1037, 80, 965.00]),
    r_Lb = np.array([937, 80.79, 965.00]),
    r_Ua = np.array([1097, 401.44, 1283.86]),
    r_Ub = np.array([997, 497.44, 1283.86]),
    #np.array([1059, 442.2, 1217.2]),#ra UCA _OBJ
    # np.array([982.9, 411.5, 1255.2]),#rb
    # np.array([1130.9, 20.7, 1316.8]),#rc 
    # np.array([1000.5, 570.3, 939.2]),#ro 
    # np.array([993.4, 500.7, 902.8]),#rk  LCA_OBJ
    # r_La = np.array([1043, 80.0, 965]),#Lower Control Arm bush pivot inner 
    # r_Lb = np.array([943, 80.0, 965]),#Lower Control Arm bush pivot outer
    # r_Ua = np.array([1109, 81.6, 1283.8]),# Upper Control Arm bush pivot inner 
    # r_Ub = np.array([1009, 81.6, 1283]),# Upper Control Arm bush pivot outer 
    susp_type=currveh.susp_Type,
    GVW = 542.68,
    b = 763.95,
    CG_height = 330.72,
    slr = currveh.slr,
    dlr = currveh.dlr,
    initial_camber = currveh.initial_camber,
    toe_in = currveh.toe_in,
    twf = currveh.twf,
    twr = currveh.twr,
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