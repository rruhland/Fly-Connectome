# Camera clock correction before evaluation

The Python parity test rejected a delayed practice image with an impossible host stamp of 1.400092888 s at a 1.400000 s control read. The noise generator in CL2065 jitters the nominal reception stamp in either direction. Physical samples were already historical because simulated exposure age had been subtracted. The resulting mark still cannot be treated as delivered.

Stop the first acquisition before completing the first role, discard all provisional coefficients and restart both from zero using exactly the original seeds and protocol. Exclude a practice sample if its nominal reception plus 4.81 ms processing would be after the read. Keep the preexisting camera and bank code unchanged. Require test coverage of the clock fence and read-by-read parity for each memory mode. No evaluation outcomes have been opened.
