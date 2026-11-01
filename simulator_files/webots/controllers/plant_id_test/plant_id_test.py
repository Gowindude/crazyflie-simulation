from controller import Robot
import numpy as np
import csv
import sys

sys.path.append('../../../../control_design')
from allocation import k_f

robot = Robot()
timestep = int(robot.getBasicTimeStep())
DT = timestep / 1000.0

motors = []
for name, sign in [("m1_motor", -1), ("m2_motor", 1), ("m3_motor", -1), ("m4_motor", 1)]:
    m = robot.getDevice(name)
    m.setPosition(float('inf'))
    m.setVelocity(0)
    motors.append((m, sign))

gps = robot.getDevice("gps")
gps.enable(timestep)

OMEGA = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
N_TICKS = 130  # ~1.04s at DT=0.008

log = []
tick = 0
while robot.step(timestep) != -1 and tick < N_TICKS:
    for m, sign in motors:
        m.setVelocity(sign * OMEGA)
    z = gps.getValues()[2]
    log.append((tick, tick * DT, z))
    tick += 1

with open(f"plant_id_{int(OMEGA)}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["tick", "t", "z"])
    writer.writerows(log)

t_arr = np.array([row[1] for row in log])
z_arr = np.array([row[2] for row in log])
coeffs = np.polyfit(t_arr, z_arr, 2)
a_z = 2 * coeffs[0]
m_eff = 4 * k_f * OMEGA**2 / (a_z + 9.81)

print(f"omega={OMEGA}  fitted a_z={a_z:.4f} m/s^2  m_eff={m_eff:.5f} kg")
