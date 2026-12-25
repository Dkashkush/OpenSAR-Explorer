# Real-data test results

These are the results of running OpenSAR Explorer on real NISAR and Sentinel-1 products with the
**Real-data test** workflow (`.github/workflows/real-data-test.yml`), in October 2026, and (Forests & Biomass, at
below) on NISAR GCOV over four Indian forests and (Disasters) over two floodplains, two hill areas and one
earthquake in November 2026. Each run searches ASF,
reads only the part of each file that covers the area (about 20 GB of products per run is never
downloaded), compares the two satellites, and checks both against GNSS stations from the Nevada Geodetic
Laboratory. GNSS rates are measured over each satellite's own dates.

All rates are vertical, in mm/yr; negative means sinking.

## Mexico City: the strong-signal check (passed)

Mexico City sinks by about 25-30 cm/yr in the old lake bed, far above the noise, so it tests the sign and
the size of the measurements.

| | NISAR | Sentinel-1 (ARIA) | Sentinel-1 (OPERA) |
|---|---|---|---|
| Data | 9 consecutive pairs, Oct 30 2025 → Feb 27 2026, ascending track 19 | 9 consecutive pairs, Oct 31 2025 → Feb 22 2026, ascending track 78 | 1 file, Nov 28 2025 → Feb 26 2026, descending track 143 |
| Station MMX1 (lake bed): GNSS over the same dates | −270 ± 6 | −255 ± 7 | −292 ± 10 |
| Station MMX1: InSAR | **−278** | **−231** | **−264** |
| Agreement with NISAR (all pixels) | | r = 0.73 | r = 0.87 |
| Fastest 5% of the main subsiding area | −263 | | −280 |
| Rate noise (estimated) | 18 | 31 | n/a (single file) |

What this shows:

- **Signs and units are right for all three product types.** NISAR, ARIA and OPERA all show the
  subsidence bowl as sinking, at the rate GNSS measures, within about 10-30 mm/yr.
- The vertical projection works across viewing directions: OPERA (descending) agrees with NISAR
  (ascending) at r = 0.87.
- The remaining NISAR − Sentinel-1 differences are mostly a smooth tilt across the city (about 120 mm/yr
  end to end; 43 mm/yr RMS after removing it), the typical signature of atmosphere on individual dates.
- Only 2 NGL stations have current data inside the area, so the maps are tied to GNSS with a single shift.
  More stations (or a longer period) would let the app remove that tilt.

### Mexico City with both orbit directions

Re-run with ascending and descending passes for both satellites (8 consecutive pairs per direction, Nov 2025 –
Feb 2026; NISAR tracks 19 and 113, Sentinel-1 ARIA tracks 78 and 143), so vertical and east-west motion are
separated instead of assuming the ground only moves up and down:

| | One direction | Both directions |
|---|---|---|
| Agreement NISAR vs Sentinel-1 (all pixels) | r = 0.73 | **r = 0.88** |
| Tilt between the two maps | 219 mm/yr | **22 mm/yr** |
| MMX1: GNSS vs NISAR (same dates) | −270 vs −278 | −278 vs **−279** |
| MMX1: GNSS vs Sentinel-1 (same dates) | −255 vs −231 | −280 vs −253 |
| East-west motion | not measured | none above the noise (≈ 30 mm/yr), as expected: Chaussard et al. (2014) and Cigna & Tapete (2021) both find the motion in Mexico City is overwhelmingly vertical |

Combining directions also averages the atmosphere of more acquisition dates, which is why the tilt between
the satellites nearly disappears.

Repeated on 25 December 2026 with 9 to 10 pairs per direction and the app's faster way of reading files: r = 0.86, a tilt of
35 mm/yr, and again 7 of the 10 comparisons below agree.

### Mexico City against published studies

Five values taken from two peer-reviewed papers (page numbers in `examples/mexico_city.yaml`), compared
with the NISAR and Sentinel-1 (ARIA) run above. **7 of 10 comparisons agree.** All rates are vertical, in mm/yr.

| Study (period) | Place | Published | NISAR | Sentinel-1 | Verdict |
|---|---|---|---|---|---|
| Cigna & Tapete 2021 (Oct 2017 – Oct 2019) | GNSS station MMX1, airport | −294 | −245 | −229 | both consistent |
| Cigna & Tapete 2021 (2017–2019) | Central Nezahualcóyotl, peaks | −350 to −387 | −278 | −261 | both lower |
| Cigna & Tapete 2021 (2017–2019) | Metropolitan Cathedral | −70 to −88 | −51 | −115 | both consistent |
| Cigna & Tapete 2021 (Oct 2017 – Oct 2019) | TNGF, volcanic rock (stable) | +0.05 | +60 | −11 | NISAR differs, Sentinel-1 consistent |
| Chaussard et al. 2014 (2007–2011) | Eastern Mexico City, maximum | −300 | −278 | −261 | both consistent |

Reading the three differences:
- **Nezahualcóyotl peaks:** both satellites agree with each other (−278, −261) and are about 25% below the
  2017–2019 peaks. Likely reasons: the district centre used is approximate (the paper gives no coordinates),
  this run's pixels are 90 m (finer maps show sharper peaks), and the period differs by 6-8 years. They match
  the 2007–2011 maximum of about −300.
- **Stable volcanic rock (TNGF):** NISAR reads +60 where the ground is stable; Sentinel-1 reads −11. This is the
  smooth tilt left in the NISAR map (the west of the city reads +15 to +50 in NISAR). With only 2 GNSS
  stations, the tilt cannot be removed; a weather-model (troposphere) correction or a longer period would.

Papers:
- Cigna, F., & Tapete, D. (2021). Present-day land subsidence rates, surface faulting hazard and risk in Mexico
  City with 2014–2020 Sentinel-1 IW InSAR. *Remote Sensing of Environment*, 253, 112161.
  https://doi.org/10.1016/j.rse.2020.112161
- Chaussard, E., Wdowinski, S., Cabral-Cano, E., & Amelung, F. (2014). Land subsidence in central Mexico
  detected by ALOS InSAR time-series. *Remote Sensing of Environment*, 140, 94–106.
  https://doi.org/10.1016/j.rse.2013.08.038

## Central Valley (Tulare Lake basin): a hard case, reported honestly

Winter 2025-26 (Nov 24 → Mar 24), about 5,200 km², 9 GNSS stations.

- **Little real motion in this window.** GNSS over the same dates shows −5 to −44 mm/yr (the strongest:
  TLBN, −44 ± 7; its long-term rate is −113 mm/yr, so winter is much slower than the yearly average).
- **Large atmospheric and ionospheric errors.** NISAR pairs with strong ionosphere (up to 104 mm, 1σ, on
  Nov 24) were corrected well, which also confirms the correction's sign: the spread of that pair fell from
  107 mm to 10 mm. But over 4 months the smooth tilts that remain from the first and last dates are still
  of the order of 100 mm/yr across the area.
- With the GNSS plane tie, NISAR's leave-one-out error against the 9 stations is **51 mm/yr**. That
  matches its predicted noise (54 mm/yr): the error budget is understood, but the winter signal is too
  small for this period length.
- The Sentinel-1 product here (a single OPERA file covering only 29% of the area) disagrees with both GNSS
  (+118 mm/yr at HANF, where GNSS shows −41) and NISAR. The Mexico City test rules out a sign error, so this
  is an unreliable file for this window. The app flags it (RMSE 92 mm/yr, weak agreement).

**Conclusion:** for slow or seasonal motion, a few months of data are not enough. Use a year or more, so
the atmosphere of individual dates averages out and the seasonal cycle does not dominate.

## Tehran: a place without ready-made Sentinel-1 (NISAR alone, then HyP3 and LiCSAR)

October 2026, the example area `examples/tehran.yaml` (950 km²). No GNSS station in or near the area has data
after June 2026 (TEHN ends in July 2024), so all rates here are relative to the area median.

**1. NISAR alone.** There are no ARIA or OPERA interferograms here, so the first run continued with NISAR alone.
It used 21 pairs from ascending track 56 and descending track 136, from 30 June to 9 October 2026. The northern
strip of the area read +220 to +238 mm/yr, which could not be checked without a second satellite.

**2. Sentinel-1 ordered from ASF HyP3.** The app planned 8 Sentinel-1D pairs on the NISAR dates: ascending
track 28 and descending track 35, 4 pairs each, 12-24 days per pair, using 80 of 8,000 free credits. Sentinel-1A
had stopped imaging these tracks on 18 June 2026 and Sentinel-1D took over on 25 June, which the plan now
handles. HyP3 first validated the jobs without submitting them; then they were ordered. All 8 finished within
about 45 minutes. The next run found them automatically and read them remotely.

**3. Sentinel-1 from LiCSAR (COMET).** LiCSAR has ready-made Sentinel-1 interferograms here: frame
028A_05385_191813 (1,754 pairs) and frame 035D_05397_131013 (1,859 pairs), both covering the whole area.
The pairs run up to 31 July and 13 August 2026.

| | NISAR | Sentinel-1D (HyP3, GAMMA) | Sentinel-1 (LiCSAR, GAMMA + SNAPHU) |
|---|---|---|---|
| Pairs, period | 12, 17 Jul → 22 Sep 2026 | 8, 19 Jul → 18 Sep 2026 | 16, 19 Apr → 13 Aug 2026 |
| Area measured, mean coherence | 88%, 0.55 | 100%, 0.92 | 85%, 0.56 |
| Rate noise (1σ) | 43 mm/yr | 25 mm/yr | 25 mm/yr |
| Main subsiding area, west-centre (block medians, relative) | −136 to −149 | −107 to −174 | −104 to −172 |
| Northern strip (35.70°N) | +15 to +244 | −31 to +36 | −14 to +18 |
| Agreement with NISAR | | r = 0.54 | r = 0.30 (windows overlap only 23 Jun–13 Aug) |

What this shows:
- **The subsidence is real and confirmed.** Two independent Sentinel-1 processings (HyP3 and LiCSAR) and NISAR
  all put the main sinking in the west-centre of the area. In the HyP3 run the app marks a 121 km² area
  centred at 35.625°N, 51.210°E, averaging −180 mm/yr and reaching −253 mm/yr (relative), as "confirmed by
  two independent sensors".
- **NISAR's northern and north-eastern "uplift" is an artefact.** Both Sentinel-1 sources read about zero there.
  NISAR minus Sentinel-1 is mostly a smooth tilt of about 370 mm/yr across the area, rising toward the
  north-east. After removing it the RMS difference falls to 84 mm/yr. A smooth tilt over two months is the
  usual signature of residual ionosphere at L-band, or of atmosphere. The app flags those NISAR-only areas as
  "Sentinel-1 does not see it".
- **Fix in the app from this test:** the "In short" summary now leads with an area both satellites confirm,
  not with the largest number, which here was NISAR's unconfirmed +410 mm/yr spot.

## Mexico City with LiCSAR as the Sentinel-1 source

LiCSAR has six frames over Mexico City on four tracks. The run used 3 descending pairs from track 143,
21 May → 7 Sep 2026 (LiCSAR's network has a gap in July-August there), against 8 NISAR pairs over the same
dates. Both maps were tied to GNSS station MMX1 (−268 mm/yr over these dates).

- Agreement with NISAR: **r = 0.83**, slope 0.74.
- Published studies: 6 of 10 comparisons agree. The fastest-sinking part of Nezahualcóyotl reads −306 mm/yr in
  LiCSAR, against −300 mm/yr from Chaussard et al. (2014), and it agrees with Cigna & Tapete (2021).
- Weak points: with only 3 pairs, LiCSAR's noise is 44 mm/yr. The stable volcanic rock at TNGF reads −122 mm/yr,
  a large-scale tilt that a single GNSS station cannot remove.

This confirms LiCSAR's sign and scale: sinking reads negative, at the rates GNSS and the papers report.

## Forests & Biomass: four Indian forests (November 2026)

Run with the **Forest test** workflow (`.github/workflows/forest-test.yml`): NISAR L2 GCOV images from June to
November 2026 (12 per forest, one track and frame each, read remotely over the area only and averaged to 100 m),
compared with ESA WorldCover 2021, Hansen et al. Global Forest Change v1.13 (loss up to 2025) and ESA CCI Biomass
v7.0 (2024 for calibration, 2020 as the before-loss baseline). Biomass is above-ground, in Mg/ha (tonnes per
hectare). Checks use 30 % of each area held out in 2 km blocks.

| | Hasdeo Arand (Chhattisgarh) | Wayanad (Western Ghats) | Dehing Patkai (Assam) | Lunglei (Mizoram) |
|---|---|---|---|---|
| NISAR images | 12, track 149 D, Jun 24 – Nov 15 | 12, track 12 A, Jun 27 – Nov 18 | 12, track 62 D, Jun 18 – Nov 21 | 12, track 163 D, Jun 25 – Nov 16 |
| Forest in 2021 | 59 % of the area | 91 % (100,087 ha) | 84 % (58,567 ha) | 98 % (101,947 ha) |
| HV intact forest / mapped clearings | −10.1 / −16.7 dB | −10.4 / −12.4 dB | −10.2 / −12.1 dB | −10.9 / −11.3 dB |
| Forest vs mapped clearings, held out | 98 % balanced accuracy | 87 % | 72 % | 61 % |
| Biomass calibration | rejected (see below) | saturates ≈ 242, r = 0.61 | saturates ≈ 150, r = 0.85 | no saturation to 310, r = 0.37 |
| Mean forest biomass, NISAR / ESA CCI | – / 24 | 133 / 131 | 102 (lower bound) / 140 | 152 / 152 |
| New clearing, Jun–Nov 2026 | 1 zone, 2 ha (confirmed) | none | 1 zone, 3 ha (confirmed) | none |
| Lost since 2021, not in Hansen | none | 5 zones, 10 ha | 173 zones, 803 ha | 163 zones, 561 ha |
| Hansen loss 2021–2025 / still open | 407 ha in zones / 95 % | 1,684 ha / 8 % | 762 ha / 22 % | 7,726 ha / 0 % |

**Hasdeo Arand.** The clearest case: the open-cast coal mines leave bare ground, 6.5 dB darker than the sal forest,
so forest and cleared land separate almost perfectly. NISAR found one new 2 ha clearing at the eastern edge of the
Parsa East Kete Basan mine (22.814 N, 82.833 E), dated between 22 October and 3 November 2026 and confirmed on the
two later images, and sees 95 % of the 407 ha mapped by Hansen et al. (mostly the mine, 2021–2025) still open.
Biomass is not estimated: ESA CCI gives only 24 Mg/ha on average over this forest, and a median of 37 Mg/ha where
NISAR sees the densest canopy, so the two cannot be calibrated against each other. The first run fitted a
saturation of 12 Mg/ha from this mismatch; the app now rejects such fits and says why.

**Wayanad.** Biomass agrees closely with ESA CCI on average (133 vs 131 Mg/ha), and the radar keeps responding up to
about 240 Mg/ha in these dense evergreen and moist deciduous forests. No new clearing in the period. Hansen's 1,684 ha
of loss since 2021 is 92 % vegetated again (coffee, tea and eucalyptus plantations are harvested and regrow), only
1.9 dB below intact forest.

**Dehing Patkai.** The best biomass check of the four (held-out r = 0.85); 40 % of the forest is denser than the
radar's saturation level (≈ 150 Mg/ha), so NISAR's mean is a lower bound there and below ESA CCI's 140. One new
3 ha clearing (27.284 N, 95.737 E) between 4 and 16 October 2026, confirmed on later images. 803 ha were forest in
2021 and look open now without being in the Hansen maps (HV −13.6 to −17 dB, field and clearing levels, not radar
shadow); the area includes open-cast coal mining and tea gardens, and the borderline patches are labelled for
checking.

**Lunglei.** Shifting cultivation (jhum): plots are slashed in January–March and the fallows regrow within a year,
so Hansen's 2021–2025 clearings are now only 0.4 dB below intact forest and none look open. NISAR finds no clearing
between June and November (outside the cutting season) and 561 ha of forest that is open land in 2026 but not in
the Hansen maps, consistent with this year's jhum plots, which Hansen's 2025 maps cannot include yet. Hansen maps
1,000–1,700 ha of loss a year in this area.

**What the first runs taught, and what changed.** The first round over these four forests (same data) exposed two
problems, both fixed and covered by tests:

1. *A noisy reference map faked an early saturation* (Hasdeo Arand: 12 Mg/ha). Fitting HV against biomass-binned
   medians lets the reference map's errors flatten the curve; the curve is now fitted through medians binned both by
   biomass and by HV (the non-linear analogue of the OLS bisector), and flat or degenerate fits are rejected.
2. *Regrown clearings made forest look open* (Wayanad 1,463 ha, Dehing Patkai 6,529 ha, Lunglei 29,832 ha of
   'lost since 2021'). Where mapped clearings have regrown, the forest/cleared level learned from them sits inside
   the forest. Land now counts as open only where HV is also at least 3 dB below intact forest, the drop that
   removing the trunks produces; the same level decides new clearing and the 'still open' share.

ESA CCI Biomass is itself partly made from L-band radar, so the biomass checks are consistency checks, not fully
independent validation; field plots (for example the Forest Survey of India inventory) are the real test.

## Disasters: floods, landslides and an earthquake (November 2026)

Run with the **Flood test**, **Landslide test** and **Earthquake test** workflows on NISAR L2 GCOV (and GUNW for
the earthquake), read remotely over each area only. NISAR images over India start in June 2026, so each run
covers the 2026 monsoon and the weeks after it.

### Floods: Morigaon (Assam) and the Kosi (Bihar)

Water is mapped on 20 m cells. The water level is learned on 40 m cells, from the JRC Global Surface Water record on 70 % of the
area, and checked on the other 30 % (2 km blocks), on the drier images where never-wet land should really be dry. Every NISAR
track that sees the place is used. Each is judged by itself, then the images are put in order of time. Run on 25 December 2026.
These runs replace the ones that used a single track (compared below).

| | Morigaon, Brahmaputra floodplain | Kosi river, between its embankments | Kosi plain, east of them |
|---|---|---|---|
| Area (W, S, E, N) | 92.10, 26.10, 92.50, 26.40 | 86.28, 25.70, 86.66, 26.06 | 86.50, 25.80, 86.90, 26.15 |
| NISAR images, Jun 20 – Nov 26 | 25: 13 of track 91 D, 12 of track 141 A | 25: 13 of track 98 A, 12 of track 120 D | 20: 13 of track 98 A, 7 of track 120 D |
| Left out | 22 Aug, track 141: wind or heavy rain on the water; track 163 sees 23 % | track 48 sees 84 %, track 170 3 % | 5 images of track 120 see too little; track 170 sees 65 %, track 48 50 % |
| Driest images (reference), in the order of the tracks | Nov 23, Oct 21 | Nov 23, Nov 25 | Oct 30, Oct 20 |
| Largest flood on a NISAR image | **190.8 km² on Jul 26** | **228.6 km² on Sep 26** | **no clear flood** (at most 36.7 km², on Jul 26) |
| with a water level 0.5 dB lower, higher | 163, 222 km² | 199, 258 km² | 25, 52 km² |
| of it open water, as dark as the rivers | 108.3 km² | 228.6 km² | 19.5 km² |
| Dry land that looks like water by mistake on an ordinary image, per track | up to 40.9, 31.9 km² | up to 16.6, 18.6 km² | up to 39.8, 44.3 km² |
| Rice planting, counted apart | 105.8 km² on Jul 26 | 138.2 km² on Jul 26 | **349.3 km² on Jul 26** |
| Flooded at least once | 334.7 km² in 654 zones of 5 ha or more | 331.2 km² in 489 zones | not clear (141.9 km²) |
| on two images or more | 261.6 km² | 252.0 km² | |
| People living in it or right beside it (HRSL) | 26,192 (15,061 at the peak; 936,023 in the area) | 40,665 (23,584 at the peak; 2,346,781 in the area) | |
| Cropland flooded at least once (ESA WorldCover) | 31,798 ha | 30,743 ha | |
| Possible water under plants at some time, not counted as flood | 63.2 km² | 64.6 km² | 2.4 km² |
| Known water found / dry land called water (held out) | 95 % / 2.4 % | 97 % / 2.6 % | 58 % / 3.1 % |
| Water vs land contrast (HH) | 11.6 dB | 11.2 dB | 10.5 dB |

**Morigaon.** The flood builds from 28 km² on 20 June through 122 km² (17 July) to the peak on 26 July, still covers 171 km² on
10 August and 149 km² on 19 August, and recedes to almost nothing by mid-October. Most of the people counted live at the edge of the
flooded land, because houses stand on higher ground.

**Kosi river.** The water covers 105 km² of land on 14 July, 124 km² on 26 July and 177 km² on 2 September. By mid-September it is back
at 106 to 111 km². Then it more than doubles within two days: 105 km² on 24 September, **229 km² on 26 September**. A photograph
of 28 September shows 335 km² of water in the 78 % of this box that it could see. Of the land that NISAR called flooded two days
earlier, 92 % is wet in it, and 98 % with the cells right beside.

**Kosi plain.** The first runs reported a flood of 218 km² on 26 July here. It was rice planting, 349 km² of it on the finer cells.
What is left is no larger than the app's own mistakes, and the photograph of the day before agrees: 11 % of it was wet. The low
"known water found" is a property of the reference: this box holds little water, and the braided river's channels move, so in the
dry season much of what the JRC record calls water (occurrence ≥ 60 %) is sand bar.

#### One track misses what falls between its passes

A NISAR track repeats after 12 days. Until 25 December 2026 the app used the one that suited a place best:

| | One track | All tracks that see the place |
|---|---|---|
| Morigaon, largest flood | 251.4 km² on Jul 26 | **190.8 km²** on Jul 26 |
| Morigaon, rice planting that day | 48.7 km² | **105.8 km²** |
| Kosi river, largest flood | 165.4 km² on Aug 31 | **228.6 km² on Sep 26** |
| Kosi plain | no clear flood (38.0 km²) | no clear flood (36.7 km²) |

- **The largest flood that NISAR saw on the Kosi in 2026 fell between two passes of the first track.** That track measured 105 km² two days before it and
  60 km² ten days after it. The second track saw it (picture below).
- **Around Morigaon the first track had taken 57 km² of rice fields for flood.** Rice is sown thinly there, and from its side the young
  crop shows too weakly. The second track looks from the other side and sees it. The photographs agree: these fields are green in
  September and harvested in late November (table below). Tracks share what they know about rice for 24 days.
- **Two passes two or three days apart agree** when the water is steady: 105 and 117 km² on the Kosi in mid-July, 110 and 104 in August,
  106 and 111 in mid-September; around Morigaon 95 and 85 km² in early July, 105 and 90 in mid-September.
- **An image must be usable.** On 22 August wind or heavy rain had brought water and land around Morigaon within 3 dB of each other,
  instead of the usual 11. Taken for the driest image, it would have spoilt the second track's result.
- **There are fewer tracks than the footprints promise.** ASF lists three tracks over the Morigaon box and four over the Kosi box. Only two
  of them see the whole place, because at the edge of a swath the data end before the frame does. So the images come in pairs two or
  three days apart, and then there is none for nine or ten days. A flood that rises and falls within that gap is still missed. (An
  earlier version of this page expected an image every three to four days. That was wrong.)

![The Kosi in September 2026: NISAR's first track on the 24th, its second track on the 26th, a photograph on the 28th](kosi-september.webp)

*The Kosi, Bihar, in September 2026. Left: NISAR's track 98 on the 24th, 105 km² of land flooded (blue; rivers dark blue). Middle: track 120 on
the 26th, 229 km². Right: a photograph (Sentinel-2) of the 28th, with muddy water from bank to bank. Pictures: `scripts/radar_pictures.py
packs crest`.*

In all three areas most flooded land "floods rarely" in the JRC record. That record is built from Landsat, which seldom sees
through monsoon cloud, so it undercounts monsoon floods (the app says so).

#### Narrow channels and water under plants

Until December 2026 the app mapped water on 40 m cells and removed everything narrower than three of them. The old maps and the new
ones of one track (91 at Morigaon, 98 on the Kosi), against the same photographs (the rule that picked them is below):

| Clear water in the photographs, by its width | Morigaon, 40 m cells | 20 m cells | Kosi river, 40 m cells | 20 m cells |
|---|---|---|---|---|
| 60-80 m | 6 % | **70 %** | 25 % | **79 %** |
| 100-120 m | 21 % | **84 %** | 37 % | **89 %** |
| 140-200 m | 55 % | **85 %** | 69 % | **91 %** |
| wider | 94 % | **98 %** | 87 % | **90 %** |
| all water, clear or not | 49 % | **67 %** | 49 % | **65 %** |

The limits of the new rule were chosen on Morigaon. The Kosi had no part in that, so it is the fair test. The second tracks had no
part in it either, and do as well: of the clear water in channels 60 to 120 m wide, track 141 finds 88 % at Morigaon (track 91: 77 %), and
track 120 finds 82 % on the Kosi (track 98: 85 %). Of water only 20 to 40 m wide the app still finds a fifth.

![River arms of the Kosi on 18 October 2026: photograph, water on the old 40 m map, water on the new 20 m map](kosi-channels.webp)

*River arms of the Kosi, Bihar, on 18 October 2026: a photograph (Sentinel-2), and the water the app found in NISAR's image of the
same day, before and now. The photograph and the new map: `scripts/radar_pictures.py packs channels`.*

**Water between plants is often dark enough to count as flood.** Much of the land the app calls flooded looks green from above. From
July to September, 28-71 % of that green land around Morigaon and 47-81 % on the Kosi was as moist as only plants in water are, against
4-16 % of dry green land (moisture index LSWI + 0.05 ≥ greenness EVI, the test for flooded rice of Xiao et al. 2005).

**Where the sign is weaker**, the app shows "possible water under plants" apart and does not count it: both channels fell, but not
as far as over open water. In the photographs of July to September 26-58 % of it was wet around Morigaon and 27-70 % on the Kosi, about half in all,
against 14-47 % of the other land within 200 m of water. So it is a hint, no more.

#### Rice planting looks like a flood, and how the app tells them apart

In India farmers fill rice fields with water for planting, mostly from June to August. The fields go as dark as in a flood.
The images that follow give them away:

| Median HH (dB) | 20 Jun | 14 Jul | 26 Jul | 19 Aug | 12 Sep | 24 Sep | 18 Oct | 11 Nov |
|---|---|---|---|---|---|---|---|---|
| Kosi plain, open water on 26 July | −11.0 | −15.8 | −16.5 | −8.5 | −4.0 | **−1.2** | −2.2 | −7.8 |
| Kosi plain, land never under water | −9.0 | −8.2 | −8.5 | −7.2 | −5.5 | −4.2 | −5.0 | −8.0 |
| Morigaon, open water on land on 26 July | −11.0 | −16.8 | −16.8 | −14.8 | −14.2 | −13.0 | −8.5 | −9.8 |

On the Kosi plain the echo rises within weeks to far above the land around, and HH ends up 16 dB above HV: upright stems
standing in water, a growing rice crop. Around Morigaon the water stays dark for two and a half months, and the echo never
rises above its surroundings.

So a cell counts as **rice planting** when, 36 to 120 days after an image shows it under water, HH is at least 8 dB higher than on
that image and at least 12 dB above HV, unless it showed such a crop before (then a standing crop went under, and it stays
a flood). The majority within 100 m decides, and only cropland counts (ESA WorldCover). Images too recent for this are
marked "too early to tell".

Photographs (Sentinel-2) agree. The table shows the median vegetation index of the fields taken for rice planting on 26 July
and of the land taken for flood:

| | 25 Jul | mid-August | mid-September | mid-October | November |
|---|---|---|---|---|---|
| Kosi plain, rice planting (349 km²) | 0.24 | 0.79 | 0.79 | 0.82 | 0.34 (19 Nov) |
| Kosi river, rice planting (138 km²) | 0.18 | 0.77 | 0.82 | 0.83 | 0.38 (19 Nov) |
| Kosi river, flood | 0.08 | 0.37 | 0.44 | 0.65 | 0.53 (19 Nov) |
| Morigaon, rice planting (106 km²) | | 0.37 (13 Aug), 0.49 (18 Aug) | 0.81 | 0.79 | 0.33 (26 Nov) |
| Morigaon, flood | | 0.48 (13 Aug), 0.54 (18 Aug) | 0.67 | 0.71 | 0.48 (26 Nov) |

Bare fields in July, green by August or September, harvested in November: rice. With a limit of 11 or 13 dB instead of 12 the
plain's figure changes by only 1 or 4 %, and the Kosi's largest flood, in September, not at all. Around Morigaon the limit matters: there the
flood of 26 July would be 22 km² smaller or 24 km² larger. Some rice fields are probably still in Morigaon's flood figures.

#### Checked by camera

**Morigaon: the camera missed the flood's rise and peak.** `scripts/camera_pictures.py --log` measures, for each of the 46
complete Sentinel-2 passes from June to November, how much of the ground was visible, and the water on the clear, haze-free
ones (green brighter than short-wave infrared, scaled to the whole box; `docs/morigaon-2026-camera.json`). On 11 passes in a
row, from 29 June to 8 August, it saw about a fifth of the ground at best, and on seven of them nothing but cloud. NISAR
passed five times in those weeks.

| Camera date (ground visible) | All water, camera | NISAR, track 91 | NISAR, track 141 |
|---|---|---|---|
| 13 Aug (92 %) | 255 km² | 326 km² (19 Aug) | 374 km² (10 Aug) |
| 14 Sep (78 %) | 160 km² | 222 km² (12 Sep) | 208 km² (15 Sep) |
| 22 Sep (87 %) | 135 km² | 176 km² (24 Sep) | 168 km² (27 Sep) |
| 7 Oct (96 %) | 123 km² | 108 km² (6 Oct) | 128 km² (9 Oct) |
| 22 Oct (99 %) | 92 km² | 75 km² (18 Oct) | 99 km² (21 Oct) |
| 27 Oct (98 %) | 87 km² | 86 km² (30 Oct) | 108 km² (2 Nov) |
| 13 Nov (100 %) | 78 km² | 79 km² (11 Nov) | 100 km² (14 Nov) |
| 26 Nov (94 %) | 80 km² | 82 km² (23 Nov) | 109 km² (26 Nov) |

In August and September NISAR counts far more than the camera. Much of that is water between plants, where the camera sees leaves; on
19 August part of it may be too much (below). In November track 91 agrees with the camera to within 2 km², while track 141 counts 22 to
29 km² more: from its side, more dry land looks as dark as water. That is why each track is compared with its own driest image, and why
no flood smaller than 1.5 times a track's own mistakes is called clear.

Three clear-looking dates (26 June, 17 October, 6 November) are left out: a thin haze over the whole scene makes dry land read
as water. The peak itself has no photograph to check it. The camera glimpsed 8 % of the ground on 29 July, three days later,
through haze, which settles nothing.

**Cell by cell** (`scripts/compare_camera.py`, 20 m cells, only ground the camera could see). The photographs were picked by a rule,
not by their result: for each NISAR pass, of every track, the nearest one within six days that shows at least a quarter of the ground
with little haze. "Wet" is water plus plants in water:

| Camera, NISAR | Ground seen | Clear water found: 60-80 / 100-120 / 140-200 m wide / wider | Flooded land: water + plants in water | Land NISAR sees dry: water + plants in water |
|---|---|---|---|---|
| **Kosi river** 25 Jun, 20 Jun, track 98 | 1,405 km² | 78 / 66 / 76 / 91 % | 10 km²: 75 + 3 %, 9 % beside | 1 + 0 % |
| 25 Jun, 22 Jun, track 120 | 1,405 km² | 71 / 68 / 77 / 92 % | 13 km²: 59 + 4 %, 17 % beside | 1 + 0 % |
| 25 Jul, 26 Jul, track 98 | 470 km² | 81 / 86 / 90 / 95 % | 35 km²: 54 + 16 %, 15 % beside | 6 + 4 % |
| 19 Aug, 19 Aug (same day), track 98 | 493 km² | 75 / 93 / 96 / 88 % | 33 km²: 53 + 23 %, 16 % beside | 3 + 5 % |
| 19 Aug, 21 Aug, track 120 | 493 km² | 72 / 92 / 96 / 90 % | 31 km²: 52 + 22 %, 16 % beside | 4 + 5 % |
| 13 Sep, 12 Sep, track 98 | 755 km² | 75 / 88 / 91 / 93 % | 63 km²: 68 + 20 %, 7 % beside | 6 + 9 % |
| 13 Sep, 14 Sep, track 120 | 755 km² | 76 / 87 / 92 / 96 % | 65 km²: 67 + 21 %, 8 % beside | 5 + 9 % |
| 20 Sep, 24 Sep, track 98 | 743 km² | 41 / 58 / 62 / 61 % | 61 km²: 46 + 43 %, 7 % beside | 6 + 17 % |
| 28 Sep, 26 Sep, track 120 | 1,190 km² | 53 / 61 / 62 / 72 % | 178 km²: 72 + 20 %, 6 % beside | 13 + 12 % |
| 3 Oct, 6 Oct, track 98 | 1,277 km² | 79 / 87 / 91 / 95 % | 45 km²: 72 + 21 %, 5 % beside | 6 + 11 % |
| 3 Oct, 8 Oct, track 120 | 1,277 km² | 81 / 89 / 93 / 97 % | 64 km²: 62 + 23 %, 8 % beside | 6 + 11 % |
| 18 Oct, 18 Oct (same day), track 98 | 1,421 km² | 79 / 96 / 97 / 99 % | 25 km²: 52 + 33 %, 6 % beside | 1 + 15 % |
| 18 Oct, 20 Oct, track 120 | 1,421 km² | 76 / 93 / 95 / 99 % | 22 km²: 52 + 31 %, 7 % beside | 1 + 14 % |
| 2 Nov, 30 Oct, track 98 | 966 km² | 83 / 89 / 91 / 94 % | 10 km²: 61 + 22 %, 8 % beside | 2 + 8 % |
| 2 Nov, 1 Nov, track 120 | 966 km² | 86 / 92 / 95 / 96 % | 9 km²: 64 + 18 %, 10 % beside | 2 + 8 % |
| 12 Nov, 11 Nov, track 98 | 1,533 km² | 94 / 99 / 99 / 99 % | 4 km²: 54 + 16 %, 8 % beside | 1 + 9 % |
| 12 Nov, 13 Nov, track 120 | 1,533 km² | 89 / 99 / 98 / 99 % | 4 km²: 49 + 25 %, 9 % beside | 1 + 9 % |
| 19 Nov, 23 Nov, track 98 | 1,525 km² | 88 / 98 / 99 / 99 % | none | 1 + 9 % |
| 19 Nov, 25 Nov, track 120 | 1,525 km² | 86 / 97 / 98 / 99 % | none | 1 + 9 % |
| **Morigaon** 13 Aug, 10 Aug, track 141 | 1,234 km² | 79 / 89 / 94 / 99 % | 149 km²: 41 + 26 %, 17 % beside | 6 + 11 % |
| 18 Aug, 19 Aug, track 91 | 744 km² | 70 / 82 / 87 / 98 % | 71 km²: 28 + 17 %, 19 % beside | 5 + 8 % |
| 14 Sep, 12 Sep, track 91 | 1,041 km² | 72 / 88 / 89 / 98 % | 74 km²: 34 + 43 %, 13 % beside | 3 + 11 % |
| 14 Sep, 15 Sep, track 141 | 1,041 km² | 84 / 92 / 92 / 99 % | 63 km²: 35 + 45 %, 12 % beside | 3 + 12 % |
| 22 Sep, 24 Sep, track 91 | 1,174 km² | 58 / 75 / 76 / 96 % | 54 km²: 24 + 45 %, 16 % beside | 3 + 10 % |
| 27 Sep, 27 Sep (same day), track 141 | 846 km² | 86 / 93 / 96 / 99 % | 34 km²: 20 + 50 %, 17 % beside | 2 + 9 % |
| 7 Oct, 6 Oct, track 91 | 1,294 km² | 77 / 89 / 89 / 98 % | 20 km²: 30 + 51 %, 10 % beside | 2 + 11 % |
| 7 Oct, 9 Oct, track 141 | 1,294 km² | 86 / 93 / 92 / 99 % | 18 km²: 23 + 51 %, 13 % beside | 2 + 11 % |
| 22 Oct, 18 Oct, track 91 | 1,330 km² | 65 / 81 / 82 / 97 % | 6 km²: 23 + 41 %, 15 % beside | 2 + 6 % |
| 22 Oct, 21 Oct, track 141 | 1,330 km² | 82 / 90 / 91 / 98 % | none | 2 + 6 % |
| 1 Nov, 30 Oct, track 91 | 686 km² | 75 / 93 / 95 / 99 % | 3 km²: 17 + 15 %, 13 % beside | 2 + 5 % |
| 1 Nov, 2 Nov, track 141 | 686 km² | 80 / 94 / 97 / 100 % | 5 km²: 15 + 20 %, 10 % beside | 2 + 5 % |
| 11 Nov, 11 Nov (same day), track 91 | 588 km² | 54 / 79 / 64 / 74 % | 2 km²: 10 + 12 %, 12 % beside | 5 + 19 % |
| 13 Nov, 14 Nov, track 141 | 1,344 km² | 87 / 91 / 91 / 97 % | 11 km²: 12 + 16 %, 4 % beside | 2 + 5 % |
| 26 Nov, 23 Nov, track 91 | 1,264 km² | 84 / 92 / 90 / 98 % | none | 2 + 6 % |
| 26 Nov, 26 Nov (same day), track 141 | 1,264 km² | 91 / 95 / 94 / 99 % | 15 km²: 15 + 19 %, 6 % beside | 1 + 6 % |

What this says:

- **On the Kosi, what the app calls flooded is under water**: 75 % of it on 19 August, the same day, and 91 % with the cells right beside.
  For the largest flood, against a photograph two days later, it is 92 % and 98 %.
- **Around Morigaon it is right in September and on 10 August, and weaker on 19 August.** In September the camera confirms 69 to 80 %, for the
  pass of 10 August 66 %, and 84 to 92 % with the cells right beside. A day before the pass of 19 August it confirms 46 %, and 65 % with
  the cells right beside. Wind had brightened the rivers that day, so the app had raised its water level by the full decibel it allows.
  The level of 26 July, the peak, was raised as well (0.85 dB). The range given above for the peak, 163 to 222 km², is meant for this.
- **In November little of what still looks flooded is wet** (22 to 34 %): it is no larger than the app's own mistakes.
- **The app still misses water**: channels under about 60 m, wet edges, and much of the water with plants in it.
- Single cells at the edges are not reliable.

### Landslides: Kullu (Himachal Pradesh) and Wayanad (Kerala), whole monsoon

The first images of June against the last ones up to mid-November: all of the 2026 monsoon's slides. 40 m cells, forested
slopes steeper than 15° (Copernicus DEM), HV drop of at least 3 dB measured against the typical change within about
1.5 km, patches of at least 1 ha. Run in December 2026.

| | Kullu (Beas valley) | Wayanad (Mundakkai–Chooralmala hills) |
|---|---|---|
| NISAR images | track 55 A: 2 before (Jun 18, 30), 4 after (Oct 4 – Nov 9) | track 12 A (frames 7 + 8): 1 before (Jun 27), 4 after (Oct 1 – Nov 6) |
| Forested steep slopes checked | 371.6 km² | 92.6 km² |
| Steep grass, shrub, crop or bare slopes, not checked | 240.5 km² | 7.1 km² |
| Possible scars | 1 of 1.1 ha at 3,663 m, marked "snow or frost?"; **photographs show the forest still standing** | **none** |
| No-event check (false alarms to expect) | 0 % of slopes | 0 % |

So no landslide of 1 ha or more was found on the forested slopes of either area. On Kullu's 240 km² of open slopes the app
cannot say. The bare track of Wayanad's July 2024 slide is still visible from space, in photographs and in NISAR's HV
image, and was correctly not reported as new.

**It took three runs to get Kullu right**, each checked against Sentinel-2 photographs:

1. *November, all vegetated slopes: 17 "scars", 39.5 ha, 4 times the noise.* Thirteen of them, including the largest
   (12 ha at 31.780 N, 77.238 E), were compared with photographs. All 13 are open grass slopes that turned greener, like
   the land around them (vegetation index from about 0.33-0.70 to 0.65-0.86), with no scar. The no-event check did not
   reveal this, because it compares images of the same season. Since then only slopes that were forested before are
   checked (at least half tree cover in ESA WorldCover, and HV of at least −16 dB).
2. *December, forest only: 4 spots, 6.1 ha, all above 2,700 m.* The trees are still standing in photographs of
   20 September, 2 October and 24 November. The "after" images were from 9 November to 15 December, and frozen trees echo
   weaker. Since then a whole monsoon is judged on images up to 15 November.
3. *The run in the table above: 1 spot*, one of those four.

### Earthquake: M7.0, eastern Tibet, 22 October 2026

The largest earthquake in and around India in the USGS catalogue since mid-June 2026 (us6000u43g, 192 km ENE of
Nagqu, 18 km deep), at 4,100-5,757 m. Run again on 25 December 2026 with the app's present rules.

| | |
|---|---|
| Interferogram across the earthquake | NISAR GUNW, track 91 D, **Oct 18 → Oct 30** (12 days), 96 % of the area, coherence 0.64 |
| Ground shift (line of sight, relative to the outer part of the area) | **up to 47 cm toward and 51 cm away from the satellite** |
| Area that moved 5 cm or more | 2,653 km² (of about 3,600 km²) |
| Possible damage, backscatter | 1.8 ha of built-up land (2.2 %) changed by 3 dB or more in HH, against 0.6 % with no event in between; snow may play a part, because the images after it are from 30 October to 5 December |
| Possible damage, coherence | 5.9 ha of built-up land (0.8 km² in the area) lost 0.3 or more coherence |
| Possible landslides | 4 spots (5.9 ha) on the 0.3 km² of forested slopes there, labelled "possible (snow or frost?)". The other 2,053 km² of steep slopes are grass, shrub or bare and cannot be checked. (Before the forest-only rule the app had flagged 563 small scars here.) |
| People | HRSL has no tile over this area, so people are not counted |

This run is what fixed three things. The first runs picked the shortest pair across the event (track 40 A,
Oct 14 → 26), which covered only 1 % of the area; pairs are now ranked by how much of the area they cover. The
first run also lined the unwrapped pieces up within half a cycle (the right choice for slow subsidence), which
folded the earthquake's tens of centimetres into ±5 cm; across a rupture the pieces are now kept as unwrapped.
And frozen ground and snow lowered HV across the whole plateau by 3.1 dB (74 % of flat land "dropped"), which the
first landslide rule took for 3,216 scars; drops are now measured against the change around each slope.

## What changed in the app because of these tests

| Found in a real run | Fix |
|---|---|
| Separately unwrapped pieces made fake ±500-1000 mm/yr spots | NISAR pieces are lined up by whole cycles; C-band keeps the largest piece |
| Sentinel-1 pairs from 2025 compared with NISAR pairs from 2026 | Each satellite's dates are chosen to overlap the other's |
| OPERA files were chained the wrong way | Path search through reference-date changes, as in opera-utils |
| Rate noise overstated (165 mm/yr) | Atmosphere counted once per gapless chain, pixel noise once per pair |
| "Uplift" reported where the area just sank less than its median | Maps tied to GNSS (absolute); wording depends on the reference |
| GNSS compared over the wrong period | GNSS measured over each satellite's own dates |
| Smooth tilt dominates short periods | GNSS plane tie with leave-one-out checking (with ≥ 5 stations) |
| A track that only clips the area was chosen | Geometry and frames chosen by footprint coverage |
| A single unavailable file stopped the run | That file is skipped; a refused login still stops the run |
| Single-pixel outliers reported as peaks | Peak = fastest 5% of the area |
| No Sentinel-1 interferograms for the area stopped the run | The run continues with NISAR alone; Sentinel-1 can be ordered from HyP3 |
| Sentinel-1A handed its tracks to Sentinel-1D in mid-2026 | HyP3 plan chooses the satellite whose images match the NISAR dates |
| An unconfirmed NISAR-only spot led the summary (Tehran) | Areas confirmed by both satellites lead the summary |
| No ready-made Sentinel-1 outside ARIA/OPERA regions | LiCSAR (COMET) added as a free, ready-made source; HyP3 ordering as the fallback |
| HRSL population was blank on every flood run (GDAL told to open .tif only, so the global .vrt failed) | The HRSL tile index is read by the app and only the tiles under the area are opened |
| Growing crops pushed the water level into dark fields (6 % of dry land called water) | Level kept so at most 3 % of never-wet land falls under it |
| That 3 % cap, learned on a day with much land under water, hid that water (Kosi plain: 23 km² instead of 218 km²) | One level learned from the drier half of the images; each image moves it by at most 1 dB |
| Rice fields filled for planting were called flood (Kosi plain: 203 of 218 km², and 348 of 386 km² on today's finer cells; Kosi river: half of the "largest flood", on the wrong date) | Later images decide: a young rice crop raises HH by 8 dB or more, to 12 dB or more above HV; such fields are counted apart |
| A "flood" no larger than the app's own mistakes led the summary | Below 1.5 times the dry land that looks like water on an ordinary image, the result says "no clear flood" |
| Two thirds or more of the channels 60 to 120 m wide were missed (found: 14 % at Morigaon, 32 % on the Kosi) | Water mapped on 20 m cells instead of 40 m, and a dark cell counts only near a clearly dark core, so dry sand stays out: now 77 % and 85 % |
| The largest flood that NISAR saw on the Kosi in 2026 (229 km² on 26 September) fell between two passes of the one track that was used | All tracks that see the area are used: each is judged by itself, then the images are put in order of time |
| More than half of the rice fields around Morigaon were still counted as flood (57 of 106 km²), because one track sees thinly sown rice too weakly | Tracks share for 24 days which fields were being planted |
| An image with wind or heavy rain on the water passed for the driest one and spoilt its track's result (Morigaon, 22 August, track 141) | Images with less than half of the usual contrast between water and land are left out |
| Footprints promise more than the images hold near the edge of a swath (Kosi, track 48: at least 90 % of the area on paper, 84 % in the images) | The masks of three images per track are read before the tracks are chosen |
| People counted by the wet share of 40 m cells put dry houses into the water beside them | Counted on the exact 20 m cells, and said as "in it or right beside it" |
| Crop growth reported as 600 km² of "flooded vegetation" (Kosi, Sep–Oct) | HH must rise 2 dB more than HV, near open water; cropland left out (paddies are flooded on purpose) |
| Frozen ground and snow made 3,216 false landslide scars (Tibet) | Each slope's drop is measured against the change around it; uncertain runs are flagged |
| Interferogram pieces lined up within half a cycle folded an M7.0 into ±5 cm | Pieces kept as unwrapped for earthquakes |
| The shortest interferogram across the earthquake covered 1 % of the area | Pairs ranked by coverage; frames of a pass joined |
| Joined frames each warned "only 2 % valid" | Coverage judged on the joined image |
| Grass slopes turning green after the rain were reported as 17 landslides (Kullu); photographs of 13 showed no scar | Only slopes that were forested before are checked; the others are counted as "not checked" |
| Frozen forest in November and December passed for four small scars (Kullu) | A whole monsoon is judged on images up to 15 November; in winter, spots above 2,000 m are marked "snow or frost?" |

## Still to do

- Fill the nine to ten days between NISAR's pairs of passes with Sentinel-1, whose radar sees water as well.
- Test the rice rule where rice is sown thinly (Morigaon), with field data.
- Fit the rate as a trend through all dates (time-series velocity), not only end minus start. That averages
  the atmosphere of every date and should cut the noise substantially.
- Read incidence angles from OPERA's DISP-S1-STATIC product (38° is assumed now; about 5% scale error).
- Re-run both sites over a full year once OPERA products for mid-2026 are published.
- Add published rates for the Central Valley (e.g. from the California DWR InSAR data or the papers in
  [validation-guide.md](validation-guide.md)), taken from the sources themselves.
