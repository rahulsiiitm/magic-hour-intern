# Bundled typography

All fonts are licensed under SIL Open Font License 1.1. Font binaries are
bundled in the package; rendering does not download fonts or substitute them.

| Registry key | File | Source | License file |
| --- | --- | --- | --- |
| italianno_regular | Italianno-Regular.ttf | [Google Fonts Italianno](https://github.com/google/fonts/tree/main/ofl/italianno) | OFL-Italianno.txt |
| great_vibes_regular | GreatVibes-Regular.ttf | [Google Fonts Great Vibes](https://github.com/google/fonts/tree/main/ofl/greatvibes) | OFL-GreatVibes.txt |
| parisienne_regular | Parisienne-Regular.ttf | [Google Fonts Parisienne](https://github.com/google/fonts/tree/main/ofl/parisienne) | OFL-Parisienne.txt |
| roboto_bold | Roboto-Bold.ttf | [Google Fonts Roboto v3.015](https://github.com/google/fonts/tree/main/ofl/roboto) | OFL-Roboto.txt |
| montserrat_bold | Montserrat-Bold.ttf | [Montserrat upstream](https://github.com/JulietaUla/Montserrat/blob/master/fonts/ttf/Montserrat-Bold.ttf) | OFL.txt |
| montserrat_extra_bold | Montserrat-ExtraBold.ttf | [Montserrat](https://github.com/JulietaUla/Montserrat) | OFL.txt |
| allura_regular | Allura-Regular.ttf | [Google Fonts Allura](https://github.com/google/fonts/tree/main/ofl/allura) | OFL-Allura.txt |
| instrument_serif_italic | InstrumentSerif-Italic.ttf | [Instrument Serif](https://github.com/Instrument/instrument-serif) | OFL-InstrumentSerif.txt |
| space_grotesk_medium | SpaceGrotesk-Medium.ttf | [Google Fonts Space Grotesk](https://github.com/google/fonts/tree/main/ofl/spacegrotesk) | OFL-SpaceGrotesk.txt |
| space_grotesk_bold | SpaceGrotesk-Bold.ttf | [Google Fonts Space Grotesk](https://github.com/google/fonts/tree/main/ofl/spacegrotesk) | OFL-SpaceGrotesk.txt |
| inter_medium | Inter-Medium.ttf | [Google Fonts Inter](https://github.com/google/fonts/tree/main/ofl/inter) | OFL-Inter.txt |
| inter_bold | Inter-Bold.ttf | [Google Fonts Inter](https://github.com/google/fonts/tree/main/ofl/inter) | OFL-Inter.txt |
| manrope_medium | Manrope-Medium.ttf | [Google Fonts Manrope](https://github.com/google/fonts/tree/main/ofl/manrope) | OFL-Manrope.txt |
| manrope_extra_bold | Manrope-ExtraBold.ttf | [Google Fonts Manrope](https://github.com/google/fonts/tree/main/ofl/manrope) | OFL-Manrope.txt |
| poppins_semibold | Poppins-SemiBold.ttf | [Google Fonts Poppins](https://github.com/google/fonts/tree/main/ofl/poppins) | OFL-Poppins.txt |
| poppins_extra_bold | Poppins-ExtraBold.ttf | [Google Fonts Poppins](https://github.com/google/fonts/tree/main/ofl/poppins) | OFL-Poppins.txt |
| anton_regular | Anton-Regular.ttf | [Google Fonts Anton](https://github.com/google/fonts/tree/main/ofl/anton) | OFL-Anton.txt |
| barlow_condensed_semibold | BarlowCondensed-SemiBold.ttf | [Google Fonts Barlow Condensed](https://github.com/google/fonts/tree/main/ofl/barlowcondensed) | OFL-BarlowCondensed.txt |
| barlow_condensed_bold | BarlowCondensed-Bold.ttf | [Google Fonts Barlow Condensed](https://github.com/google/fonts/tree/main/ofl/barlowcondensed) | OFL-BarlowCondensed.txt |
| rajdhani_semibold | Rajdhani-SemiBold.ttf | [Google Fonts Rajdhani](https://github.com/google/fonts/tree/main/ofl/rajdhani) | OFL-Rajdhani.txt |
| rajdhani_bold | Rajdhani-Bold.ttf | [Google Fonts Rajdhani](https://github.com/google/fonts/tree/main/ofl/rajdhani) | OFL-Rajdhani.txt |
| cormorant_garamond_semibold | CormorantGaramond-SemiBold.ttf | [Google Fonts Cormorant Garamond](https://github.com/google/fonts/tree/main/ofl/cormorantgaramond) | OFL-CormorantGaramond.txt |
| cormorant_garamond_bold | CormorantGaramond-Bold.ttf | [Google Fonts Cormorant Garamond](https://github.com/google/fonts/tree/main/ofl/cormorantgaramond) | OFL-CormorantGaramond.txt |
| playfair_display_semibold | PlayfairDisplay-SemiBold.ttf | [Google Fonts Playfair Display](https://github.com/google/fonts/tree/main/ofl/playfairdisplay) | OFL-PlayfairDisplay.txt |
| playfair_display_bold | PlayfairDisplay-Bold.ttf | [Google Fonts Playfair Display](https://github.com/google/fonts/tree/main/ofl/playfairdisplay) | OFL-PlayfairDisplay.txt |
| caveat_bold | Caveat-Bold.ttf | [Google Fonts Caveat](https://github.com/google/fonts/tree/main/ofl/caveat) | OFL-Caveat.txt |

V3 uses Montserrat Bold (700) and Allura Regular. Primary resolved optical scale
is 1.00. Allura's pair scale is 1.375 with its 1.20 font compensation and V3's
1.12 keyword multiplier, giving a final highlight scale of 1.848. Its upward
baseline adjustment is 0.030 of its own em. Script is drawn as a whole run at
zero tracking.

Roboto-Bold.ttf is a static instance of canonical Google Fonts Roboto v3.015
(`Roboto[wdth,wght].ttf`), fixed at native `wght=700`, `wdth=100` using the
already available fontTools 4.64.0 instancer with updated name records. It is
not synthetically emboldened or stretched. The source metadata identifies
upstream commit `91d5d3e5b81efa04a77925cc609fdcdd7ee663d1`. OS/2 weight is 700,
width class is 5, PostScript name is Roboto-Bold, and no variable axes remain.
No runtime dependency was added; only the static TTF and OFL are required.

Source SHA-256: `d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134`.

Bundled static SHA-256: `052f37954cc7f3ba979cca370959ea07a891b254c823e3a2defd87e41c07bd6a`.

V1/V2 retain their existing font files and typography pairs. Roboto Bold remains
registered for explicit custom pairs.

Space Grotesk Medium/Bold, Inter Medium/Bold (optical size 14), Manrope
Medium/ExtraBold, Cormorant Garamond SemiBold/Bold, Playfair Display
SemiBold/Bold, and Caveat Bold are static instances generated from the official
Google Fonts variable binaries using fontTools 4.64.0 with updated name tables.
Poppins SemiBold/ExtraBold, Anton Regular, Barlow Condensed SemiBold/Bold, and
Rajdhani SemiBold/Bold are official static Google Fonts binaries. Only these
caption-useful weights are bundled; no runtime download or fontTools dependency
is required.
