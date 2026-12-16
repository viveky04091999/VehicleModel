import numpy as np
from VehicleModel4Wh import Vehicle
from Instances.Quad.base import Golf, MRF13570R1269S
currveh = Golf()
currtire = MRF13570R1269S()
instance = Vehicle(
    np.array([1084.34053402, 303.38567667, 1385.66492746]), #r_A -  Top of the Kingpin
    np.array([941.25000000, 415.00000000, 1008.24694683]), # Tierod Outer Ball Joint
    np.array([954.83783380, 166.07352507, 1030.84182627]), # Tierod Inner Ball Joint
    np.array([ 1000.00000000, 490.00000000, 937.20000000]), # Wheel Center
    np.array([ 993.99814148, 416.22663517, 875.43178553]), # Bottom of the Kingpin
    r_La = np.array([903.99814148, 123.22903310, 910.58547610]), # Lower A-Arm Bush Front
    r_Lb = np.array([1083.99814148, 123.22903310, 910.58547610]), # Lower A-Arm Bush Rear
    r_strut= np.array([1013.35526173, 363.2945, 972.4731]), # Strut bottom
    GVW = 534.8,
    b = 1108.52,
    CG_height = 203.79, # Height of CG above wheel centre
    slr = currveh.slr,
    dlr = currveh.dlr,
    initial_camber = currveh.initial_camber,
    toe_in = currveh.toe_in,
    twf = currveh.twf,
    twr= currveh.twr,
    wb =  2320,
    #wb = currveh.wb,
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