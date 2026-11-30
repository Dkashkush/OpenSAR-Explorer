# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Module 3, Disasters. Floods first: where land is under water after heavy rain or a cyclone, from NISAR L-band
radar (which sees through cloud, at night, and under vegetation), checked against the JRC Global Surface Water
record, with the people, fields and built-up land affected.

* ``reference``: JRC Global Surface Water occurrence (where water normally is) and the HRSL population map
* ``water``: open water and flooded vegetation from NISAR GCOV backscatter, the water level learned per area
* ``pipeline``: runs it all for one area and writes maps, tables and a report
"""
