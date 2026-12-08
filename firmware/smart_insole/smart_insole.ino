/**
 * smart_insole.ino
 * ================
 * Firmware cho Seeed Studio XIAO ESP32C3
 * Đọc 4x FSR402 → truyền BLE 50Hz → PC bác sĩ
 *
 * Phần cứng (mỗi FSR: 3.3V — FSR — điểm đo ADC — 10kΩ — GND):
 *   S1 (ụ ngón cái)  → D2 / GPIO4  (ADC nội ESP32)
 *   S2 (ngón cái)    → ADS1115 A0  (D3 không dùng được: xung đột chân strapping khi boot)
 *   S3 (ụ ngón út)   → D0 / GPIO2  (ADC nội ESP32)
 *   S4 (gót chân)    → D1 / GPIO3  (ADC nội ESP32)
 *   ADS1115: SDA→D4(GPIO6), SCL→D5(GPIO7), VDD→3.3V, ADDR→GND (0x48)
 *
 * Đơn vị: cả 4 kênh đều là ĐIỆN ÁP mV (0–3300). Áp lực tăng → điện áp tăng.
 *   - ADC nội: analogReadMilliVolts() (đã hiệu chuẩn eFuse của chip).
 *   - ADS1115 GAIN_ONE: 1 LSB = 0.125 mV.
 *   Không đảo giá trị, không bật INPUT_PULLUP (điện trở kéo lên ~45 kΩ bên trong
 *   sẽ mắc song song với FSR và làm sai cầu phân áp).
 *   Backend đổi điện áp → đại lượng tỉ lệ lực: G = V / (3300 − V).
 *
 * BLE Packet (8 bytes, big-endian uint16, mV):
 *   [0,1] S1   [2,3] S2   [4,5] S3   [6,7] S4
 *
 * Thư viện cần cài:
 *   - NimBLE-Arduino  (by h2zero)      ← thay ArduinoBLE
 *   - Adafruit ADS1X15 (by Adafruit)
 *   - Wire (built-in)
 */

#include <NimBLEDevice.h>
#include <Wire.h>
#include <Adafruit_ADS1X15.h>

// ---------------------------------------------------------------------------
// Cấu hình chân
// ---------------------------------------------------------------------------

#define PIN_S1   4    // GPIO4 = D2 — ụ ngón cái (ESP32 ADC)
#define PIN_S3   2    // GPIO2 = D0 — ụ ngón út  (ESP32 ADC)
#define PIN_S4   3    // GPIO3 = D1 — gót chân    (ESP32 ADC)
// S2 đọc qua ADS1115 channel 0

#define LED_PIN  10   // XIAO ESP32C3: LED vàng GPIO10

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

#define SAMPLE_INTERVAL_MS   20    // 50Hz = mỗi 20ms 1 sample
#define OVERSAMPLE_COUNT      4    // oversampling để giảm noise ADC
#define MAX_MV             3300    // điện áp nguồn cầu phân áp

// ---------------------------------------------------------------------------
// BLE UUIDs — phải khớp với bleServices.js
// ---------------------------------------------------------------------------

#define BLE_DEVICE_NAME         "SmartInsole"
#define BLE_SERVICE_UUID        "12345678-1234-5678-1234-56789abcdef0"
#define BLE_CHARACTERISTIC_UUID "12345678-1234-5678-1234-56789abcdef1"

// ---------------------------------------------------------------------------
// Đối tượng toàn cục
// ---------------------------------------------------------------------------

Adafruit_ADS1115 ads;
bool adsReady = false;
NimBLEServer*         pServer   = nullptr;
NimBLECharacteristic* pSensorChar = nullptr;
bool bleConnected = false;

unsigned long lastSampleTime = 0;

// ---------------------------------------------------------------------------
// BLE Server Callbacks — theo dõi connect/disconnect
// ---------------------------------------------------------------------------

class ServerCallbacks : public NimBLEServerCallbacks {
  void onConnect(NimBLEServer* pServer, NimBLEConnInfo& connInfo) override {
    bleConnected = true;
    lastSampleTime = millis();      // bắt đầu nhịp 50 Hz từ lúc kết nối
    digitalWrite(LED_PIN, HIGH);
    Serial.println("[BLE] Client kết nối");
  }
  void onDisconnect(NimBLEServer* pServer, NimBLEConnInfo& connInfo, int reason) override {
    bleConnected = false;
    digitalWrite(LED_PIN, LOW);
    Serial.println("[BLE] Client ngắt kết nối — quảng bá lại...");
    NimBLEDevice::startAdvertising();
  }
};

// ---------------------------------------------------------------------------
// Helper: đọc điện áp (mV) từ ADC nội ESP32, có oversampling
// ---------------------------------------------------------------------------

uint16_t readMilliVoltsOversampled(uint8_t pin) {
  uint32_t sum = 0;
  for (uint8_t i = 0; i < OVERSAMPLE_COUNT; i++) {
    sum += analogReadMilliVolts(pin);
  }
  uint32_t mv = sum / OVERSAMPLE_COUNT;
  return (uint16_t)(mv > MAX_MV ? MAX_MV : mv);
}

// ---------------------------------------------------------------------------
// Helper: đọc ADS1115 channel 0 (S2)
// ---------------------------------------------------------------------------

uint16_t _lastS2 = 0;

uint16_t readADS1115() {
  if (!adsReady) return 0;
  // Chế độ continuous: thanh ghi kết quả luôn chứa lần chuyển đổi mới nhất (860 SPS ≫ 50 Hz),
  // không cần (và không nên) chờ bit OS — bit này không có ý nghĩa ở chế độ continuous.
  int16_t raw = ads.getLastConversionResults();
  if (raw < 0) raw = 0;
  uint32_t mv = ((uint32_t)raw * 125UL) / 1000UL;   // GAIN_ONE: 0.125 mV/LSB
  _lastS2 = (uint16_t)(mv > MAX_MV ? MAX_MV : mv);
  return _lastS2;
}

// ---------------------------------------------------------------------------
// Helper: đóng gói 8 bytes big-endian
// [0,1]=S1  [2,3]=S2  [4,5]=S3  [6,7]=S4
// ---------------------------------------------------------------------------

void packPacket(uint8_t* buf,
                uint16_t s1, uint16_t s2,
                uint16_t s3, uint16_t s4) {
  buf[0] = (s1 >> 8) & 0xFF;  buf[1] = s1 & 0xFF;
  buf[2] = (s2 >> 8) & 0xFF;  buf[3] = s2 & 0xFF;
  buf[4] = (s3 >> 8) & 0xFF;  buf[5] = s3 & 0xFF;
  buf[6] = (s4 >> 8) & 0xFF;  buf[7] = s4 & 0xFF;
}

// ---------------------------------------------------------------------------
// Helper: in Serial debug ở 5Hz (không làm nghẽn vòng lặp 50Hz)
// ---------------------------------------------------------------------------

void printSerial(uint16_t s1, uint16_t s2,
                 uint16_t s3, uint16_t s4,
                 unsigned long ts) {
  static unsigned long lastPrint = 0;
  if (!Serial) return;              // chạy pin, không cắm USB → bỏ qua, tránh chờ cổng USB-CDC
  if (ts - lastPrint < 200) return;
  lastPrint = ts;
  Serial.print("S1="); Serial.print(s1);
  Serial.print(" S2="); Serial.print(s2);
  Serial.print(" S3="); Serial.print(s3);
  Serial.print(" S4="); Serial.print(s4);
  Serial.print(" t="); Serial.println(ts);
}

// ---------------------------------------------------------------------------
// setup()
// ---------------------------------------------------------------------------

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("[SmartInsole] Khởi động...");

  // LED
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  // ADC ESP32
  analogReadResolution(12);
  // KHÔNG dùng INPUT_PULLUP: cầu phân áp đã có 10 kΩ xuống GND
  analogSetPinAttenuation(PIN_S1, ADC_11db);
  analogSetPinAttenuation(PIN_S3, ADC_11db);
  analogSetPinAttenuation(PIN_S4, ADC_11db);


  // ADS1115
  Wire.begin(6, 7);   // SDA=GPIO6(D4), SCL=GPIO7(D5)
  adsReady = ads.begin(0x48);
  if (!adsReady) {
    Serial.println("[ERROR] Không tìm thấy ADS1115 tại 0x48!");
    Serial.println("  Kiểm tra: SDA→D4, SCL→D5, VDD→3.3V, ADDR→GND");
  } else {
    ads.setGain(GAIN_ONE);               // ±4.096V, 3.3V → max ~26400
    ads.setDataRate(RATE_ADS1115_860SPS);
    ads.startADCReading(ADS1X15_REG_CONFIG_MUX_SINGLE_0, /*continuous=*/true);
    Serial.println("[OK] ADS1115 sẵn sàng (GAIN_ONE, continuous 860SPS)");
  }

  // NimBLE
  NimBLEDevice::init(BLE_DEVICE_NAME);
  // NimBLEDevice::setDeviceName(BLE_DEVICE_NAME);
  // NimBLE-Arduino 2.x: setPower() nhận số dBm (KHÔNG phải hằng ESP_PWR_LVL_*).
  // Code cũ truyền ESP_PWR_LVL_P9 (= 11) nên thực tế chạy +12 dBm.
  // 20 = mức tối đa của ESP32-C3 (~+20 dBm). Nếu pin tụt nhanh có thể hạ xuống 15 hoặc 12.
  NimBLEDevice::setPower(20);

  pServer = NimBLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  NimBLEService* pService = pServer->createService(BLE_SERVICE_UUID);

  pSensorChar = pService->createCharacteristic(
    BLE_CHARACTERISTIC_UUID,
    NIMBLE_PROPERTY::NOTIFY
  );

  pService->start();

  NimBLEAdvertising* pAdv = NimBLEDevice::getAdvertising();
  pAdv->setName(BLE_DEVICE_NAME);
  pAdv->addServiceUUID(BLE_SERVICE_UUID);
  pAdv->start();

  Serial.print("[BLE] Đang quảng bá: ");
  Serial.println(BLE_DEVICE_NAME);
  Serial.println("[BLE] Chờ kết nối từ trình duyệt...");
  Serial.println("--------------------------------------");
}

// ---------------------------------------------------------------------------
// loop()
// ---------------------------------------------------------------------------

void loop() {
  if (!bleConnected) {
    // Nhịp tim LED khi đang quảng bá: chớp 50 ms mỗi giây → nhìn là biết bo còn chạy
    // (kể cả khi chạy pin, không có Serial). Đã kết nối thì LED sáng liên tục.
    digitalWrite(LED_PIN, (millis() % 1000) < 50 ? HIGH : LOW);
    delay(10);
    return;
  }

  unsigned long now = millis();
  if (now - lastSampleTime < SAMPLE_INTERVAL_MS) return;
  lastSampleTime += SAMPLE_INTERVAL_MS;  // ← bù trừ drift, không reset về now
  // Nếu bị tụt lại quá nhiều (ví dụ I2C treo 100ms), reset về now để tránh burst
  if (now - lastSampleTime > SAMPLE_INTERVAL_MS * 3) lastSampleTime = now;

  // Đọc 4 sensor
  uint16_t raw_s1 = readMilliVoltsOversampled(PIN_S1);
  uint16_t raw_s2 = readADS1115();
  uint16_t raw_s3 = readMilliVoltsOversampled(PIN_S3);
  uint16_t raw_s4 = readMilliVoltsOversampled(PIN_S4);

  // Đóng gói + gửi BLE notify
  uint8_t packet[8];
  packPacket(packet, raw_s1, raw_s2, raw_s3, raw_s4);
  pSensorChar->setValue(packet, 8);
  pSensorChar->notify();

  // Debug Serial
  printSerial(raw_s1, raw_s2, raw_s3, raw_s4, now);
}
