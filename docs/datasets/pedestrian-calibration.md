# Public pedestrian trajectories for calibration

The calibration adapter reads one locally staged Jülich PeTrack run and its publisher JSON sidecar into pedestrian IDs, frame times in seconds, planar positions in metres, and per-run geometry metadata. Source WKT and notes are retained as supplied. The existing ETH/UCY parsed-track type can be adapted when authorized data are available. Measurement areas, time windows, direction and aperture are explicit caller inputs.

## Methods and deliberate omissions

Density and speed follow the classic measurement-area method, and flow follows line-crossing (N–t) counting, as implemented in Jülich's PedPy. [PedPy analysis methods](https://pedpy.readthedocs.io/stable/api/methods.html)
The existing NumPy dependency covers this fixed-geometry subset, so the adapter omits a PedPy dependency and skips Voronoi density and speed.
The lane index measures two-band separation and can under-score multi-lane segregation. For example, equally populated, symmetrically spaced lanes ordered `+`, `−`, `−`, `+` score zero. A local laning order parameter can capture multiple lanes. [Rex and Löwen (2007)](https://doi.org/10.1103/PhysRevE.75.051402)

## Sources and terms

Reviewed 2026-12-02. The five Jülich trajectory-only text archives and their run metadata were staged externally for research.

| Dataset | Official source | Licence or research terms | Redistribution | Size | Citation |
| --- | --- | --- | --- | ---: | --- |
| Jülich Corridor, unidirectional flow | [Archive](https://ped.fz-juelich.de/da/doku.php?id=corridor5) | Research use with source credit (archive terms¹) | Dataset permission unverified | 24,769,703 B ZIP | [10.34735/ped.2013.6](https://doi.org/10.34735/ped.2013.6) |
| Jülich Corridor, bidirectional flow | [Archive](https://ped.fz-juelich.de/da/doku.php?id=corridor6) | Research use with source credit (archive terms¹) | Dataset permission unverified | 54,141,576 B ZIP | [10.34735/ped.2013.5](https://doi.org/10.34735/ped.2013.5) |
| Jülich Bottleneck (HERMES) | [Archive](https://ped.fz-juelich.de/da/doku.php?id=hermes_bottleneck) | Research use with source credit (archive terms¹) | Dataset permission unverified | 5,734,950 B ZIP | [10.34735/ped.2009.6](https://doi.org/10.34735/ped.2009.6) |
| Jülich Crossing, 90 degree angle | [Archive](https://ped.fz-juelich.de/da/doku.php?id=crossing_90) | Research use with source credit (archive terms¹) | Dataset permission unverified | 86,275,721 B ZIP | [10.34735/ped.2013.4](https://doi.org/10.34735/ped.2013.4) |
| Jülich Crossing, 120 degree angle | [Archive](https://ped.fz-juelich.de/da/doku.php?id=crossing_120) | Research use with source credit (archive terms¹) | Dataset permission unverified | 53,230,547 B ZIP | [10.34735/ped.2013.3](https://doi.org/10.34735/ped.2013.3) |
| ETH BIWI Walking Pedestrians (ETH, Hotel) | [ETH Computer Vision Lab](https://vision.ee.ethz.ch/datsets.html) | Dataset-specific terms and version unverified. Official page offers downloads and names the paper. | Unverified | 397 KB listed for annotations. 79,753,734 B for annotations plus videos (HTTP header). | [Pellegrini et al. 2009](https://doi.org/10.1109/ICCV.2009.5459260) |
| UCY Crowds Data (Crowds by Example benchmark family) | [UCY Graphics, Crowds Data](https://graphics.cs.ucy.ac.cy/index.php/portfolio) | Dataset-specific terms and version unverified. Official project describes public access and links the video and VSP bundle. | Unverified | 158,883,825 B for full ZIP (HTTP header). Separate benchmark-subset size unverified. | [Lerner et al. 2010](https://doi.org/10.1111/j.1467-8659.2010.01808.x) (UCY source guidance), [Lerner et al. 2007](https://doi.org/10.1111/j.1467-8659.2007.01089.x) (benchmark reference) |

¹ The [Jülich archive](https://ped.fz-juelich.de/da/doku.php?id=start) permits further research with source credit. Each landing page lists [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) for wiki content. The dataset DOI records omit a rights statement, so coverage of the separate trajectory ZIPs by that licence is unverified. Use the dataset DOI citation when crediting a run.

## Citations

- Forschungszentrum Jülich, University of Wuppertal, Stefan Holl, Maik Boltes, Wolfgang Mehner, and Armin Seyfried (2013). *Corridor, unidirectional flow*. Forschungszentrum Jülich, dataset. [DOI](https://doi.org/10.34735/ped.2013.6)
- Forschungszentrum Jülich, University of Wuppertal, University of Siegen, Stefan Holl, Maik Boltes, Wolfgang Mehner, and Armin Seyfried (2013). *Corridor, bidirectional flow*. Forschungszentrum Jülich, dataset. [DOI](https://doi.org/10.34735/ped.2013.5)
- Forschungszentrum Jülich, University of Wuppertal, Cologne University, Armin Seyfried, Maik Boltes, Stefan Holl, Tobias Rupprecht, and Andreas Winkens (2009). *Bottleneck*. Forschungszentrum Jülich, dataset. [DOI](https://doi.org/10.34735/ped.2009.6)
- Forschungszentrum Jülich, University of Wuppertal, University of Siegen, Stefan Holl, Maik Boltes, Wolfgang Mehner, and Armin Seyfried (2013). *Crossing, 90 degree angle*. Forschungszentrum Jülich, dataset. [DOI](https://doi.org/10.34735/ped.2013.4)
- Forschungszentrum Jülich, University of Wuppertal, University of Siegen, Stefan Holl, Maik Boltes, Wolfgang Mehner, and Armin Seyfried (2013). *Crossing, 120 degree angle*. Forschungszentrum Jülich, dataset. [DOI](https://doi.org/10.34735/ped.2013.3)
- S. Pellegrini, A. Ess, K. Schindler, and L. Van Gool (2009). *You'll Never Walk Alone: Modeling Social Behavior for Multi-target Tracking*. 2009 IEEE 12th International Conference on Computer Vision, 261–268. [DOI](https://doi.org/10.1109/ICCV.2009.5459260)
- Alon Lerner, Yiorgos Chrysanthou, Ariel Shamir, and Daniel Cohen-Or (2010). *Context-Dependent Crowd Evaluation*. Computer Graphics Forum 29(7), 2197–2206. [DOI](https://doi.org/10.1111/j.1467-8659.2010.01808.x)
- Alon Lerner, Yiorgos Chrysanthou, and Dani Lischinski (2007). *Crowds by Example*. Computer Graphics Forum 26(3), 655–664. [DOI](https://doi.org/10.1111/j.1467-8659.2007.01089.x)

## Reproduction

The [checksum manifest](pedestrian-calibration.sha256) lists original ZIPs and JSON metadata relative to the data staging root. Verify with `sha256sum --strict -c` from that root and extract the trajectory text into a new empty directory. Example unidirectional run, using the published 5 m corridor width and a central 4 m span (20 m²):

```python
from pathlib import Path

from robot_sf.data.external.pedestrian_calibration import (
    MeasurementArea,
    load_juelich_run,
    speed_density,
)

dataset = Path("juelich-unidirectional")
run = load_juelich_run(
    dataset / "extracted" / "uni_corr_500_01.txt",
    dataset / "2013unidirectional_metadata.json",
)
point = speed_density(run, MeasurementArea((-2, 2), (0, 5)), (30, 60), axis="x", direction=-1)
```

- **Fundamental diagram** uses time-averaged head count divided by rectangle area and person-time-weighted forward velocity from consecutive samples. A track with a missing velocity contributes to occupancy.
- **Bottleneck** reports directed aperture crossings per elapsed second and density in a caller-supplied rectangle. The gate uses the trajectory's linearly interpolated position and time. For `ao-240-400`, an example is `axis="y"`, `direction=-1`, `plane_m=0`, `aperture_m=(-0.3, 2.1)` and the upstream area `MeasurementArea((-0.3, 2.1), (0.5, 2.5))` (4.8 m²), over 10–70 s.
- **Bidirectional lanes** use the mean absolute correlation between longitudinal direction and lateral position in overlapping streams. Direction comes from net track displacement. The measure uses a 0.10 m/s forward-motion threshold, at least three eligible pedestrians in each direction per frame, and one second of eligible overlap. For `bi_corr_400_a_01`, an example is `MeasurementArea((-4, 4), (0, 4))` (32 m²), over 20–50 s along x.

Areas and time windows are half-open. The loader honors per-file units and frame-rate headers. Files with no such header use the experiment defaults in the adapter. The crossing data contain both centimetre rows and metre-labelled rows. Run geometries with changing layouts require window selection against the publisher's notes. The examples exercise the observables for data preparation. Calibration comparisons require matched simulator windows and equivalent geometry.
