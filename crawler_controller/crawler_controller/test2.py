import serial
import time

# Open the correct serial port
ser = serial.Serial('/dev/ttyACM0', 115200, timeout=1)
time.sleep(2)  # Wait for Arduino reset

def send_pwm(left_us, right_us):
    cmd = f"{left_us},{right_us}\n"
    ser.write(cmd.encode())
    print("Sent:", cmd.strip())

#  Sequence: Right → Forward → Left → Forward → Right → Stop
try:
    send_pwm(1500, 1500)
    time.sleep(5)
    # 1. Turn slightly right for 2 seconds
    send_pwm(1550, 1555) 
    time.sleep(2)

    send_pwm(1555, 1445) # Forward
    time.sleep(3)

    send_pwm(1455, 1450) # turn left
    time.sleep(3)

    # 2. Go straight for 2 seconds
    send_pwm(1555, 1445)
    time.sleep(5)

    send_pwm(1550, 1555)  # Right
    time.sleep(1.5)

    send_pwm(1555, 1445)
    time.sleep(20)

    
    #send_pwm(1455, 1450) # turn left
    #time.sleep(1)
    send_pwm(1550, 1555) # trun right
    time.sleep(3.5)

    send_pwm(1555, 1445) # forward
    time.sleep(6)


    send_pwm(1452, 1555)  # backward
    time.sleep(5)

    send_pwm(1455, 1450) # turn left
    time.sleep(4)


    # 5. Turn slightly right for 2 seconds
    
    #send_pwm(1550, 1555) 


    send_pwm(1452, 1555)  # backward
    time.sleep(15)
    send_pwm(1550, 1555)  # Right
    time.sleep(1)

    send_pwm(1452, 1555)  # backward
    time.sleep(17)
    

    
    
    # 6. Stop
    send_pwm(1500, 1500)
    print("Sequence completed.")

except KeyboardInterrupt:
    send_pwm(1500, 1500)
    print("Interrupted and stopped.")
finally:
    ser.close()
