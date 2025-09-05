import serial
import time

# Open the correct serial port
ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
time.sleep(2)  # Wait for Arduino reset

def send_pwm(left_us, right_us):
    cmd = f"{left_us},{right_us}\n"
    ser.write(cmd.encode())
    print("Sent:", cmd.strip())

# 🚀 Example usage
try:
    
    #send_pwm(1555, 1450)  #Forward
    #send_pwm(1455, 1555)  # backward
    send_pwm(1455, 1450)
    time.sleep(2.0)
    send_pwm(1500, 1500)  # Stop
    time.sleep(1)
except KeyboardInterrupt:
    send_pwm(1500, 1500)
    ser.close()#
