# Bundled typography

All fonts are licensed under SIL Open Font License 1.1. Font binaries are
bundled in the package; rendering does not download fonts or substitute them.

| Registry key | File | Source | License file |
| --- | --- | --- | --- |
| roboto_bold | Roboto-Bold.ttf | [Google Fonts Roboto v3.015](https://github.com/google/fonts/tree/main/ofl/roboto) | OFL-Roboto.txt |
| montserrat_bold | Montserrat-Bold.ttf | [Montserrat upstream](https://github.com/JulietaUla/Montserrat/blob/master/fonts/ttf/Montserrat-Bold.ttf) | OFL.txt |
| montserrat_extra_bold | Montserrat-ExtraBold.ttf | [Montserrat](https://github.com/JulietaUla/Montserrat) | OFL.txt |
| allura_regular | Allura-Regular.ttf | [Google Fonts Allura](https://github.com/google/fonts/tree/main/ofl/allura) | OFL-Allura.txt |
| instrument_serif_italic | InstrumentSerif-Italic.ttf | [Instrument Serif](https://github.com/Instrument/instrument-serif) | OFL-InstrumentSerif.txt |

V3 uses Roboto Bold (700) and Allura Regular. Primary resolved optical scale
is 1.00. Allura's pair scale is 1.25 with its existing 1.20 font compensation,
so the resolved highlight scale is exactly 1.50. Its upward baseline adjustment
remains 0.025 of its own em. Script is drawn as a whole run at zero tracking.

Roboto-Bold.ttf is a static instance of canonical Google Fonts Roboto v3.015
(`Roboto[wdth,wght].ttf`), fixed at native `wght=700`, `wdth=100` using the
already available fontTools 4.64.0 instancer with updated name records. It is
not synthetically emboldened or stretched. The source metadata identifies
upstream commit `91d5d3e5b81efa04a77925cc609fdcdd7ee663d1`. OS/2 weight is 700,
width class is 5, PostScript name is Roboto-Bold, and no variable axes remain.
No runtime dependency was added; only the static TTF and OFL are required.

Source SHA-256: `d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134`.

Bundled static SHA-256: `052f37954cc7f3ba979cca370959ea07a891b254c823e3a2defd87e41c07bd6a`.

V1/V2 retain their existing font files and typography pairs. Montserrat Bold
and ExtraBold remain registered but are not used by the V3 pair.
