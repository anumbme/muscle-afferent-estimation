# Estimating muscle sensor signals from motion capture and EMG

Muscle spindles are sensors inside our muscles. They tell the nervous system how long a muscle is and how fast it is
changing length. After a stroke or spinal cord injury this feedback is disturbed, and electrical nerve stimulation could
one day help to restore it. Recording the sensors directly in people is invasive, so this project asks:

**Can their firing be estimated from ordinary movement data, fast enough for real-time stimulation?**

This is a seminar project from my M.Sc. in Medical Technology at FAU Erlangen-Nürnberg. It is software only: no
stimulator was used.

![Estimated firing of the two spindle fibre types](figures/afferent_estimates.png)
*Estimated firing of the fast (Ia) and slow (II) spindle fibres in biceps and triceps during repeated bottle lifts.*

## How it works

1. **Motion capture** (Vicon, 100 Hz): recover lost markers, fill short gaps, smooth, and compute the elbow angle.
2. **EMG** (Delsys, 2400 Hz): remove offset and mains noise, band-pass 20–450 Hz, rectify, and compute the envelope.
3. **Muscle model**: turn the elbow angle into biceps and triceps length and velocity.
4. **Spindle model** (simplified, based on Prochazka): estimate Ia and II firing from length, velocity and EMG.
5. **Analysis**: split the movement cycles into two types, align them, and compare muscles and timing.
6. **Real-time test**: rerun everything in 20 ms steps with causal filters, and add up the total delay.

## Results

One participant, one session, 13 movement cycles.

| Question | Result |
| --- | --- |
| Could the recording be used? | The labelled markers were missing in 94–98 % of the frames. After recovering them from unlabelled data, 82.4 % of the 106 s recording was usable |
| Biceps or triceps? | Estimated Ia and II firing was higher in the biceps in both movement types (p = 0.031 and 0.016) |
| Is the computation fast enough? | Yes: about 2.4 ms per second of data, roughly 400 times faster than real time on a desktop computer |
| Is the whole chain fast enough? | Not yet: about 151 ms for the motion path and 239 ms for the EMG path, against an assumed target of 100 ms. Filters and hardware cause most of the delay, not the computation |

![Real-time estimate compared with the offline estimate](figures/realtime_vs_offline.png)
*The real-time version follows the offline estimate with a delay of 90 ms. Faster filters reduce this to 40 ms, but the
signal becomes noisier.*

## Limits

- The model gains are **placeholder values**, so the results show how the method works, not true firing rates.
- The muscle model uses assumed, constant moment arms.
- The hardware delays are assumed from typical values, not measured.
- The stimulation protocol in the code is a simulated proposal. It has not been tested on anyone.

## Try it

The participant's recording is private and not included. A made-up recording lets you run everything:

```
pip install -r requirements.txt
python make_demo_recording.py
python afferent_pipeline.py demo/demo_recording.c3d
```

Figures and results are written to `output/`. They will differ from the results above, because the demo data is made up.

Run the tests with `python -m unittest -v`. They check, for example, that the pipeline recovers the known elbow angle of
the made-up recording.

| File | What it does |
| --- | --- |
| `afferent_pipeline.py` | The complete pipeline |
| `human_range_calibration.py` | Scales the estimates to the firing range reported for people |
| `report_figures.py` | Draws the report figures. Run the pipeline first |
| `make_demo_recording.py` | Creates the made-up recording |
| `test_pipeline.py` | Automated tests |

## References

- A. Prochazka, "Quantifying proprioception," *Progress in Brain Research*, vol. 123, pp. 133–142, 1999.
- E. Formento et al., "Electrical spinal cord stimulation must preserve proprioception to enable locomotion in humans
  with spinal cord injury," *Nature Neuroscience*, vol. 21, pp. 1728–1741, 2018.

## Author

Anusha Bhavani Karunanithi · [Portfolio](https://anumbme.github.io) · [GitHub](https://github.com/anumbme)
