# Full Forms and Aviation Meanings of Selected Raw Columns

## Common Across All 5 Tables

- **CREATEDATE**: Creation Date / Timestamp (date and time the observation was logged)
- **SITE**: Sensor Site Identifier (physical location on the airfield, e.g., Runway 09, Midpoint, Runway 27)
- **ST / ST.1**: Sensor Status Flag (indicates whether the sensor reading is valid, suspect, or faulty; ST.1 is pandas' automatic name for the second ST column in the PTU table)

---

## 1. `pw` — Present Weather / Forward Scatter Sensor

- **VISIBILITY 1A**: 1-minute Average Visibility
- **VISIBILITY 10A**: 10-minute Average Visibility
- **WXNWS**: Present Weather Code in NWS (National Weather Service) format (e.g., FG for fog, RA for rain, BR for mist)
- **WMOINS**: Instantaneous Present Weather Code in WMO (World Meteorological Organization) Table 4680 numeric format
- **WMO15A**: 15-minute Prevailing Present Weather Code in WMO format
- **RAIN INTENSITY (MM/H)**: Rainfall Intensity / Rate in millimeters per hour
- **RAIN SUM (MM)**: Cumulative Rainfall Accumulation in millimeters
- **SNOW SUM (MM)**: Cumulative Snowfall / Snow Water Equivalent Accumulation in millimeters
- **BACKGROUND LUMINANCE (CD/M²)**: Ambient sky brightness measured in candelas per square meter

---

## 2. `ptu` — Pressure, Temperature & Humidity Sensor

- **PAINS (HPA)**: Instantaneous Atmospheric Pressure (at sensor/station elevation) in hectopascals
- **QNH AERODROME (HPA)**: QNH (Barometric pressure reduced to Mean Sea Level using standard atmosphere, used to set aircraft altimeters to read altitude above sea level) in hectopascals
- **TREND**: Barometric Pressure Trend (direction of pressure change: rising, falling, or steady)
- **TENDENCY**: Barometric Pressure Tendency (3-hour pressure change magnitude and characteristic code)
- **TEMP (°C)**: Ambient Air Temperature in degrees Celsius
- **RH (%)**: Relative Humidity in percentage
- **DEWPOINT (°C)**: Dew Point Temperature in degrees Celsius

---

## 3. `rvr` — Runway Visual Range Sensor

- **RVR_1A**: 1-minute Average Runway Visual Range (distance a pilot can see down the runway)
- **RVR_10A**: 10-minute Average Runway Visual Range
- **MOR_1A**: 1-minute Average Meteorological Optical Range (pure atmospheric visibility independent of runway lighting)
- **MOR_10A**: 10-minute Average Meteorological Optical Range
- **VIS1A**: 1-minute Average Visibility (from the RVR/scatterometer unit)
- **VIS10A**: 10-minute Average Visibility (from the RVR/scatterometer unit)
- **BLINS**: Instantaneous Background Luminance (ambient light sensor reading used in RVR calculation)

---

## 4. `wind` — Wind Sensor

- **WS2A (KT)**: 2-minute Average Wind Speed in knots
- **WS10A (KT)**: 10-minute Average Wind Speed in knots
- **WD2A**: 2-minute Average Wind Direction in degrees
- **WD10A**: 10-minute Average Wind Direction in degrees
- **GUST_SPEED (KT)**: Peak Wind Gust Speed in knots

---

## 5. `cloud` — Cloud / Ceilometer Sensor

- **VERVIS (FT)**: Vertical Visibility in feet (your target variable)
- **DETSTAT**: Detection Status (ceilometer sky-condition code indicating clear sky, cloud layers detected, or sky obscured / vertical visibility active)
- **CLOUDBASE (FT)**: Primary / Lowest Cloud Base (Ceiling) height in feet
- **BASE1 (FT) – BASE4 (FT)**: Cloud Base height of the 1st, 2nd, 3rd, and 4th detected cloud layers in feet
- **OCTA1 – OCTA4**: Cloud coverage amount in Oktas (eighths of sky covered, 0 to 8) for layers 1 through 4
- **TYPE1 – TYPE4**: Significant Cloud Type code (such as CB for Cumulonimbus or TCU for Towering Cumulus) for layers 1 through 4

---

