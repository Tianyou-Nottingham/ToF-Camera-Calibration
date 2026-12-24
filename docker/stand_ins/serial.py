"""Stand-in for pyserial: prints the synthetic ToF frame in the sensor's text format."""
from rig import RIG

SIGMA = 5  # as in the sample frame in read_data_utils.py


class Serial:
    def __init__(self, port, baudrate):
        self.port = port
        self.baudrate = baudrate
        self._lines = []

    def readline(self):
        if not self._lines:
            zones = RIG.frames[RIG.index][2]
            # parse_data reverses the rows, so the sensor sends the bottom row first
            rows = ["|" + "|".join(f" {d:5d} : {SIGMA:5d} " for d in r) + "|" for r in zones[::-1]]
            self._lines = ["PythonDataStart"] + rows
        return (self._lines.pop(0) + "\r\n").encode()

    def close(self):
        """Nothing to close."""
