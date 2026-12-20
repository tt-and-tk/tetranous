package tetranous.tensor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class DeviceSettingTest {

    @Test
    void getBeforeSetThrows() {
        DeviceSetting setting = new DeviceSetting();
        assertThrows(IllegalStateException.class, setting::get);
    }

    @Test
    void getReturnsSetDevice() {
        DeviceSetting setting = new DeviceSetting();
        setting.set(Device.CPU);
        assertEquals(Device.CPU, setting.get());
    }

    @Test
    void setSameDeviceAgainIsAllowed() {
        DeviceSetting setting = new DeviceSetting();
        setting.set(Device.CPU);
        setting.set(Device.CPU);
        assertEquals(Device.CPU, setting.get());
    }

    @Test
    void setNullThrows() {
        DeviceSetting setting = new DeviceSetting();
        assertThrows(NullPointerException.class, () -> setting.set(null));
    }
}
