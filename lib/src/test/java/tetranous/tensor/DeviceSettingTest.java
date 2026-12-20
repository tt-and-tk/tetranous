package tetranous.tensor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

/// {@summary [DeviceSetting]のテスト．}
class DeviceSettingTest {

    /// {@summary 設定する前に`get`を呼ぶと，例外を投げることを確かめる．}
    @Test
    void getBeforeSetThrows() {
        DeviceSetting setting = new DeviceSetting();
        assertThrows(IllegalStateException.class, setting::get);
    }

    /// {@summary `get`が，設定したデバイスを返すことを確かめる．}
    @Test
    void getReturnsSetDevice() {
        DeviceSetting setting = new DeviceSetting();
        setting.set(Device.CPU);
        assertEquals(Device.CPU, setting.get());
    }

    /// {@summary 同じデバイスで設定し直せることを確かめる．}
    @Test
    void setSameDeviceAgainIsAllowed() {
        DeviceSetting setting = new DeviceSetting();
        setting.set(Device.CPU);
        setting.set(Device.CPU);
        assertEquals(Device.CPU, setting.get());
    }

    /// {@summary `null`を設定しようとすると，例外を投げることを確かめる．}
    @Test
    void setNullThrows() {
        DeviceSetting setting = new DeviceSetting();
        assertThrows(NullPointerException.class, () -> setting.set(null));
    }
}
