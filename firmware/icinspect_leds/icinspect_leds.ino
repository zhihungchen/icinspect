// ICInspect LED controller (Arduino Nano), S8550 high-side switch version (2026-11-30)
// LEDs are powered from a separate 5 V (the Pi 5 V, two wires each for power and GND) through S8550 (PNP); Nano pin LOW = on, HIGH = off.
// Each channel: E → +5 V, C → LED line, B via 1 kΩ → Nano D2..D5, B via 10 kΩ → +5 V (pull-up).
// Protocol at 115200: L1010 → OK 1010; ? → ICINSPECT-LED 4 <state>
const uint8_t N = 4;
const uint8_t PINS[N] = {2, 3, 4, 5};   // wire colours: L1 blue, L2 green, L3 red, L4 yellow
const bool ACTIVE_LOW = true;
char state[N + 1] = "0000";
char buf[24];
uint8_t len = 0;

void writeLed(uint8_t i, bool on) { digitalWrite(PINS[i], (on != ACTIVE_LOW) ? HIGH : LOW); }
void apply() { for (uint8_t i = 0; i < N; i++) writeLed(i, state[i] == '1'); }

void handle(const char *cmd) {
  if (strcmp(cmd, "?") == 0) { Serial.print("ICINSPECT-LED 4 "); Serial.println(state); return; }
  if (cmd[0] == 'L' && strlen(cmd) == N + 1) {
    for (uint8_t i = 0; i < N; i++) {
      char c = cmd[i + 1];
      if (c != '0' && c != '1') { Serial.print("ERR "); Serial.println(cmd); return; }
    }
    for (uint8_t i = 0; i < N; i++) state[i] = cmd[i + 1];
    apply();
    Serial.print("OK "); Serial.println(state);
    return;
  }
  Serial.print("ERR "); Serial.println(cmd);
}

void setup() {
  for (uint8_t i = 0; i < N; i++) { writeLed(i, false); pinMode(PINS[i], OUTPUT); writeLed(i, false); }
  Serial.begin(115200);
  Serial.println("READY ICINSPECT-LED 4");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { if (len) { buf[len] = 0; handle(buf); len = 0; } }
    else if (len < sizeof(buf) - 1) buf[len++] = c;
  }
}
