# ==========================================
# SIGNO V2 — ESP32-S3
# Acquisition des données et affichage en français
# MicroPython / Thonny
# ==========================================

import network
import time
import json
from machine import Pin, ADC, I2C
from umqtt.simple import MQTTClient


# ==========================================
# 1. CONFIGURATION
# ==========================================

WIFI_SSID = "CLASSE-INTERN"
WIFI_PASSWORD = "Ez434C-j6DZ.cX!-Ez434C-j6DZ.cX!UW0&a_oMxidka]gF/KXP"

MQTT_HOST = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = b"signo_v1_morocco_fattasse_2026"
MQTT_CLIENT = b"signo_glove_01"

SEND_INTERVAL_MS = 100  # 10 paquets par seconde


# ==========================================
# 2. CAPTEURS FLEX
# ==========================================

flex_thumb = ADC(Pin(9))
flex_index = ADC(Pin(3))
flex_middle = ADC(Pin(4))
flex_ring = ADC(Pin(2))
flex_pinky = ADC(Pin(1))

flex_sensors = [
    flex_thumb,
    flex_index,
    flex_middle,
    flex_ring,
    flex_pinky
]

for sensor in flex_sensors:
    sensor.atten(ADC.ATTN_11DB)
    sensor.width(ADC.WIDTH_12BIT)


# ==========================================
# 3. CAPTEUR MPU6050
# ==========================================

i2c = I2C(
    0,
    scl=Pin(6),
    sda=Pin(5),
    freq=400000
)

MPU_ADDR = 0x68

# Réveil du capteur
i2c.writeto_mem(MPU_ADDR, 0x6B, b"\x00")

# Configuration de l'accéléromètre : ±2 g
i2c.writeto_mem(MPU_ADDR, 0x1C, b"\x00")

# Configuration du gyroscope : ±250 °/s
i2c.writeto_mem(MPU_ADDR, 0x1B, b"\x00")

time.sleep_ms(100)


# ==========================================
# 4. FONCTIONS DE LECTURE
# ==========================================

def to_signed(value):
    if value > 32767:
        value -= 65536
    return value


def read_mpu6050():
    data = i2c.readfrom_mem(MPU_ADDR, 0x3B, 14)

    ax = to_signed(int.from_bytes(data[0:2], "big")) / 16384.0
    ay = to_signed(int.from_bytes(data[2:4], "big")) / 16384.0
    az = to_signed(int.from_bytes(data[4:6], "big")) / 16384.0

    gx = to_signed(int.from_bytes(data[8:10], "big")) / 131.0
    gy = to_signed(int.from_bytes(data[10:12], "big")) / 131.0
    gz = to_signed(int.from_bytes(data[12:14], "big")) / 131.0

    return ax, ay, az, gx, gy, gz


# ==========================================
# 5. CONNEXION WI-FI
# ==========================================

def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)

    if wlan.isconnected():
        print(
            f"[Wi-Fi] Déjà connecté | "
            f"Adresse IP : {wlan.ifconfig()[0]}"
        )
        return wlan

    print(f"[Wi-Fi] Connexion au réseau {WIFI_SSID}...")
    wlan.connect(WIFI_SSID, WIFI_PASSWORD)

    for _ in range(30):
        if wlan.isconnected():
            break

        print(".", end="")
        time.sleep(1)

    if wlan.isconnected():
        print(
            f"\n[Wi-Fi] Connexion réussie | "
            f"Adresse IP : {wlan.ifconfig()[0]}"
        )
        return wlan

    raise RuntimeError(
        "[Wi-Fi] Échec de la connexion au réseau."
    )


# ==========================================
# 6. CONNEXION MQTT
# ==========================================

def connect_mqtt():
    print(f"[MQTT] Connexion au serveur {MQTT_HOST}...")

    client = MQTTClient(
        MQTT_CLIENT,
        MQTT_HOST,
        port=MQTT_PORT,
        keepalive=60
    )

    try:
        client.connect()

        print(
            f"[MQTT] Connexion réussie | "
            f"Sujet : {MQTT_TOPIC.decode()}"
        )

        return client

    except Exception as e:
        print(f"[MQTT] Échec de la connexion : {e}")
        return None


# ==========================================
# 7. INITIALISATION DU PROGRAMME
# ==========================================

print("\n" + "=" * 62)
print("       SIGNO — Gant intelligent | ESP32-S3")
print("=" * 62)

connect_wifi()
mqtt = connect_mqtt()

print("\n" + "-" * 62)
print("  Démarrage de l'acquisition des données...")
print("  Appuyez sur Ctrl+C dans Thonny pour arrêter.")
print("-" * 62)
print()
print("  Capteurs Flex :")
print("  T = Pouce | I = Index | M = Majeur")
print("  R = Annulaire | P = Auriculaire")
print()
print("  MPU6050 :")
print("  ax / ay / az = Accélération (g)")
print("  gx / gy / gz = Vitesse angulaire (°/s)")
print("-" * 62)
print()


# ==========================================
# 8. ACQUISITION ET TRANSMISSION
# ==========================================

last_send = 0
count = 0

while True:
    try:
        now = time.ticks_ms()

        if time.ticks_diff(now, last_send) < SEND_INTERVAL_MS:
            time.sleep_ms(5)
            continue

        last_send = now
        count += 1

        # ----------------------------------
        # Lecture des cinq capteurs Flex
        # ----------------------------------

        t_thumb = flex_thumb.read()
        t_index = flex_index.read()
        t_middle = flex_middle.read()
        t_ring = flex_ring.read()
        t_pinky = flex_pinky.read()

        # ----------------------------------
        # Lecture du capteur MPU6050
        # ----------------------------------

        ax, ay, az, gx, gy, gz = read_mpu6050()

        # ----------------------------------
        # Affichage des mesures
        # ----------------------------------

        line = (
            f"[{count:05d}] "
            f"T={t_thumb:4d} I={t_index:4d} "
            f"M={t_middle:4d} R={t_ring:4d} "
            f"P={t_pinky:4d} | "
            f"ax={ax:+5.2f} ay={ay:+5.2f} az={az:+5.2f} | "
            f"gx={gx:+6.2f} gy={gy:+6.2f} gz={gz:+6.2f}"
        )

        print(line)

        # ----------------------------------
        # Préparation des données JSON
        # ----------------------------------

        payload = json.dumps({
            "time": now,
            "flex1": t_index,
            "flex2": t_middle,
            "flex3": t_ring,
            "flex4": t_pinky,
            "flex5": t_thumb,
            "ax": round(ax, 3),
            "ay": round(ay, 3),
            "az": round(az, 3),
            "gx": round(gx, 2),
            "gy": round(gy, 2),
            "gz": round(gz, 2)
        })

        # ----------------------------------
        # Transmission via MQTT
        # ----------------------------------

        if mqtt is not None:
            try:
                mqtt.publish(MQTT_TOPIC, payload)

            except Exception as e:
                print(
                    f"\n[MQTT] Connexion interrompue : {e}"
                )

                try:
                    mqtt.disconnect()
                except Exception:
                    pass

                mqtt = connect_mqtt()

                # Nouvelle tentative d'envoi après reconnexion
                if mqtt is not None:
                    try:
                        mqtt.publish(MQTT_TOPIC, payload)
                    except Exception as retry_error:
                        print(
                            "[MQTT] Échec de la nouvelle tentative : "
                            f"{retry_error}"
                        )
                        try:
                            mqtt.disconnect()
                        except Exception:
                            pass
                        mqtt = None

        time.sleep_ms(5)

    except KeyboardInterrupt:
        print("\n\nArrêt du programme par l'utilisateur.")
        try:
            if mqtt is not None:
                mqtt.disconnect()
        except Exception:
            pass
        break

    except Exception as e:
        print(f"\n[ERREUR] {e}")
        time.sleep(1)