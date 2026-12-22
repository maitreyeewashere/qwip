
import qwip

def test_sensors_list():
    # Test that the returned sensors list is not empty
    sensors = qwip.list_sensors()
    assert isinstance(sensors, list)
    assert len(sensors) > 0
