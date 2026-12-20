package tetranous.tensor;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

/// {@summary [DeviceSetting]のテスト．}  
class DeviceSettingTest {

    /// {@summary 設定する前の`get`は，`IllegalStateException`を投げる．}  
    @Test
    void getBeforeSetThrows() {
        DeviceSetting setting = new DeviceSetting();
        Assertions.assertThrows(IllegalStateException.class, setting::get);
    }

    /// {@summary `get`は，設定したデバイスを返す．}  
    @Test
    void getReturnsSetDevice() {
        DeviceSetting setting = new DeviceSetting();
        setting.set(Device.CPU);
        Assertions.assertEquals(Device.CPU, setting.get());
    }

    /// {@summary 設定済みのデバイスと同じデバイスは，設定し直せる．}  
    @Test
    void setSameDeviceAgainIsAllowed() {
        DeviceSetting setting = new DeviceSetting();
        setting.set(Device.CPU);
        setting.set(Device.CPU);
        Assertions.assertEquals(Device.CPU, setting.get());
    }

    /// {@summary `set`は，`null`に対して`NullPointerException`を投げる．}  
    @Test
    void setNullThrows() {
        DeviceSetting setting = new DeviceSetting();
        Assertions.assertThrows(NullPointerException.class, () -> setting.set(null));
    }
}
