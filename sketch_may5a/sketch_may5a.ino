#include <SPI.h>
#include <MFRC522.h>
#include <DHT.h>
#include <Servo.h>
#include <TM1637Display.h>

// ─── PIN DEFINITIONS ─────────────────────────────────────────
#define TRIG_PIN 2
#define ECHO_PIN 3
#define DHT_PIN 4
#define MOTOR_PIN 5
#define SERVO_PIN 6
#define JOY_BTN_PIN 7
#define BUZZER_PIN 8
#define RST_PIN 9
#define SS_PIN 10

#define RED_LED_PIN A4
#define JOY_X A0
#define JOY_Y A1
#define DISP_CLK A2
#define DISP_DIO A3
#define GREEN_LED A5

// ─── COMPONENT SETUP ─────────────────────────────────────────
MFRC522 rfid(SS_PIN, RST_PIN); 
DHT dht(DHT_PIN, DHT11);
Servo steeringServo;
TM1637Display display(DISP_CLK, DISP_DIO);

// ─── SYSTEM STATE ────────────────────────────────────────────
bool isEngineRunning = true; 
String authorizedTag = "DE AD BE EF";

// ─── TIMERS ──────────────────────────────────────────────────
unsigned long lastPingTime = 0;
unsigned long lastEnvTime = 0;
unsigned long lastJoyTime = 0;

// 🔥 LED BLINK VARIABLES
unsigned long previousBlinkMillis = 0;
bool greenLedState = LOW;
int blinkInterval = 0;

// ─── SETUP ───────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);
  SPI.begin();
  rfid.PCD_Init();
  dht.begin();
  
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(MOTOR_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(JOY_BTN_PIN, INPUT_PULLUP);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(GREEN_LED, OUTPUT);   // ✅ ADDED
  
  steeringServo.attach(SERVO_PIN);
  steeringServo.write(90);
  
  display.setBrightness(0x0f);
  display.clear();
  
  tone(BUZZER_PIN, 1500, 200);
  delay(250);
  tone(BUZZER_PIN, 2000, 200);
  
  Serial.println("SYSTEM_BOOT: AWAITING_RFID");
}

// ─── LOOP ────────────────────────────────────────────────────
void loop() {
  unsigned long currentMillis = millis();

  // ==========================================
  // STATE 1: IGNITION LOCKED
  // ==========================================
  if (!isEngineRunning) {
    display.showNumberDecEx(0000, 0b01000000, true);
    if (rfid.PICC_IsNewCardPresent() && rfid.PICC_ReadCardSerial()) {
      isEngineRunning = true;
      tone(BUZZER_PIN, 1000, 500);  
      Serial.println("ADAS_READY"); 
      analogWrite(MOTOR_PIN, 150);  
      rfid.PICC_HaltA(); 
    }
    return; 
  }

  // ==========================================
  // STATE 2: ADAS ACTIVE
  // ==========================================

  // SERIAL COMMANDS
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd == "TAKEOVER_DROWSY") {
      analogWrite(MOTOR_PIN, 0);
      steeringServo.write(45);
      
      for(int i = 0; i < 10; i++) {
        digitalWrite(RED_LED_PIN, HIGH);
        delay(50);
        digitalWrite(RED_LED_PIN, LOW);
        delay(50);
      }
      
      steeringServo.write(90);
    }
    
    else if (cmd == "WARN_DROWSY") {
      for(int i = 0; i < 3; i++) {
        digitalWrite(RED_LED_PIN, HIGH);
        delay(150);
        digitalWrite(RED_LED_PIN, LOW);
        delay(150);
      }
    }

    else if (cmd == "BRAKE" || cmd == "BRAKE_ALERT") {
      analogWrite(MOTOR_PIN, 0); 
      tone(BUZZER_PIN, 1000, 500);
    }
    
    else if (cmd == "LANE_WARN") {
      steeringServo.write(75); 
      delay(100);
      steeringServo.write(90);
    }
  }

  // ==========================================
  // ULTRASONIC SENSOR
  // ==========================================
  if (currentMillis - lastPingTime >= 100) {
    lastPingTime = currentMillis;

    digitalWrite(TRIG_PIN, LOW); 
    delayMicroseconds(2);
    digitalWrite(TRIG_PIN, HIGH); 
    delayMicroseconds(10);
    digitalWrite(TRIG_PIN, LOW);
    
    long duration = pulseIn(ECHO_PIN, HIGH, 30000);

    if (duration > 0) {
      int distance = duration * 0.034 / 2;

      Serial.print("DIST:"); 
      Serial.println(distance);
      display.showNumberDec(distance, false);

      // MOTOR SAFETY
      if (distance < 10) {
        analogWrite(MOTOR_PIN, 0);
      }

      // 🔥 GREEN LED BLINK CONTROL
      if (distance < 10) {
        blinkInterval = 100;
      } 
      else if (distance < 20) {
        blinkInterval = 250;
      } 
      else if (distance < 50) {
        blinkInterval = 600;
      } 
      else {
        blinkInterval = 0;
        digitalWrite(GREEN_LED, LOW);
      }
    }
  }

  // ==========================================
  // JOYSTICK CONTROL
  // ==========================================
  if (currentMillis - lastJoyTime >= 50) {
    lastJoyTime = currentMillis;
    int joyX = analogRead(JOY_X);
    int steeringAngle = map(joyX, 0, 1023, 45, 135);
    if (abs(steeringAngle - 90) > 5) { 
       steeringServo.write(steeringAngle);
    }
  }

  // ==========================================
  // TEMPERATURE SAFETY
  // ==========================================
  if (currentMillis - lastEnvTime >= 3000) {
    lastEnvTime = currentMillis;
    float tempC = dht.readTemperature();

    if (!isnan(tempC) && tempC > 45.0) { 
        Serial.println("ALARM_CABIN_TEMP");
        analogWrite(MOTOR_PIN, 0); 
        tone(BUZZER_PIN, 4000, 1000); 
    }
  }

  // ==========================================
  // NON-BLOCKING GREEN LED BLINK ENGINE
  // ==========================================
  if (blinkInterval > 0) {
    if (currentMillis - previousBlinkMillis >= blinkInterval) {
      previousBlinkMillis = currentMillis;
      greenLedState = !greenLedState;
      digitalWrite(GREEN_LED, greenLedState);
    }
  }
}