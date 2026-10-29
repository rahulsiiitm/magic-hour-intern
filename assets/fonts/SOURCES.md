# Bundled typography

All fonts are licensed under SIL Open Font License 1.1. Font binaries are
bundled in the package; rendering does not download fonts or substitute them.

| Registry key | File | Source | License file |
| --- | --- | --- | --- |
| akzidenz_grotesk_medium | Inter_24pt-Medium.ttf | [Google Fonts Inter](https://github.com/google/fonts/tree/main/ofl/inter) | OFL-Inter.txt |
| akzidenz_grotesk_bold | Inter_24pt-Medium.ttf | [Google Fonts Inter](https://github.com/google/fonts/tree/main/ofl/inter) | OFL-Inter.txt |
| akzidenz_grotesk_regular | Inter_24pt-Medium.ttf | [Google Fonts Inter](https://github.com/google/fonts/tree/main/ofl/inter) | OFL-Inter.txt |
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

## Discovered library catalog

All imported faces below were supplied in the local library. Font metadata and licenses are read from their bundled files. Semantic guidance is editorial, not an automatic styling rule. Variable faces render at default axes.

| Registry key | File | License |
|---|---|---|
| `akzidenz_grotesk_medium` | `Space_Grotesk/static/SpaceGrotesk-Medium.ttf` | OFL-1.1 |
| `akzidenz_grotesk_bold` | `Space_Grotesk/static/SpaceGrotesk-Bold.ttf` | OFL-1.1 |
| `akzidenz_grotesk_regular` | `Space_Grotesk/static/SpaceGrotesk-Medium.ttf` | OFL-1.1 |
| `library_abril_fatface_abrilfatface_regular` | `Abril_Fatface/AbrilFatface-Regular.ttf` | OFL-1.1 |
| `library_alex_brush_alexbrush_regular` | `Alex_Brush/AlexBrush-Regular.ttf` | OFL-1.1 |
| `library_allura_allura_regular` | `Allura/Allura-Regular.ttf` | OFL-1.1 |
| `allura_regular` | `Allura-Regular.ttf` | OFL-1.1 |
| `library_anton_anton_regular` | `Anton/Anton-Regular.ttf` | OFL-1.1 |
| `anton_regular` | `Anton-Regular.ttf` | OFL-1.1 |
| `library_audiowide_audiowide_regular` | `Audiowide/Audiowide-Regular.ttf` | OFL-1.1 |
| `library_bangers_bangers_regular` | `Bangers/Bangers-Regular.ttf` | OFL-1.1 |
| `library_barlow_condensed_barlowcondensed_bold` | `Barlow_Condensed/BarlowCondensed-Bold.ttf` | OFL-1.1 |
| `barlow_condensed_bold` | `BarlowCondensed-Bold.ttf` | OFL-1.1 |
| `barlow_condensed_semibold` | `BarlowCondensed-SemiBold.ttf` | OFL-1.1 |
| `library_black_ops_one_blackopsone_regular` | `Black_Ops_One/BlackOpsOne-Regular.ttf` | OFL-1.1 |
| `library_bungee_bungee_regular` | `Bungee/Bungee-Regular.ttf` | OFL-1.1 |
| `library_bungee_inline_bungeeinline_regular` | `Bungee_Inline/BungeeInline-Regular.ttf` | OFL-1.1 |
| `caveat_bold` | `Caveat-Bold.ttf` | OFL-1.1 |
| `library_chewy_chewy_regular` | `Chewy/Chewy-Regular.ttf` | Apache-2.0 |
| `library_cinzel_cinzel_variablefont_wght` | `Cinzel/Cinzel-VariableFont_wght.ttf` | OFL-1.1 |
| `library_cinzel_static_cinzel_black` | `Cinzel/static/Cinzel-Black.ttf` | OFL-1.1 |
| `library_cinzel_static_cinzel_bold` | `Cinzel/static/Cinzel-Bold.ttf` | OFL-1.1 |
| `library_cinzel_static_cinzel_extrabold` | `Cinzel/static/Cinzel-ExtraBold.ttf` | OFL-1.1 |
| `library_cinzel_static_cinzel_medium` | `Cinzel/static/Cinzel-Medium.ttf` | OFL-1.1 |
| `library_cinzel_static_cinzel_regular` | `Cinzel/static/Cinzel-Regular.ttf` | OFL-1.1 |
| `library_cinzel_static_cinzel_semibold` | `Cinzel/static/Cinzel-SemiBold.ttf` | OFL-1.1 |
| `library_cormorant_garamond_cormorantgaramond_italic_variablefont_wght` | `Cormorant_Garamond/CormorantGaramond-Italic-VariableFont_wght.ttf` | OFL-1.1 |
| `library_cormorant_garamond_cormorantgaramond_variablefont_wght` | `Cormorant_Garamond/CormorantGaramond-VariableFont_wght.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_bold` | `Cormorant_Garamond/static/CormorantGaramond-Bold.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_bolditalic` | `Cormorant_Garamond/static/CormorantGaramond-BoldItalic.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_italic` | `Cormorant_Garamond/static/CormorantGaramond-Italic.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_light` | `Cormorant_Garamond/static/CormorantGaramond-Light.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_lightitalic` | `Cormorant_Garamond/static/CormorantGaramond-LightItalic.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_medium` | `Cormorant_Garamond/static/CormorantGaramond-Medium.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_mediumitalic` | `Cormorant_Garamond/static/CormorantGaramond-MediumItalic.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_regular` | `Cormorant_Garamond/static/CormorantGaramond-Regular.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_semibold` | `Cormorant_Garamond/static/CormorantGaramond-SemiBold.ttf` | OFL-1.1 |
| `library_cormorant_garamond_static_cormorantgaramond_semibolditalic` | `Cormorant_Garamond/static/CormorantGaramond-SemiBoldItalic.ttf` | OFL-1.1 |
| `cormorant_garamond_bold` | `CormorantGaramond-Bold.ttf` | OFL-1.1 |
| `cormorant_garamond_semibold` | `CormorantGaramond-SemiBold.ttf` | OFL-1.1 |
| `library_dancing_script_dancingscript_variablefont_wght` | `Dancing_Script/DancingScript-VariableFont_wght.ttf` | OFL-1.1 |
| `library_dancing_script_static_dancingscript_bold` | `Dancing_Script/static/DancingScript-Bold.ttf` | OFL-1.1 |
| `library_dancing_script_static_dancingscript_medium` | `Dancing_Script/static/DancingScript-Medium.ttf` | OFL-1.1 |
| `library_dancing_script_static_dancingscript_regular` | `Dancing_Script/static/DancingScript-Regular.ttf` | OFL-1.1 |
| `library_dancing_script_static_dancingscript_semibold` | `Dancing_Script/static/DancingScript-SemiBold.ttf` | OFL-1.1 |
| `library_dm_serif_display_dmserifdisplay_italic` | `DM_Serif_Display/DMSerifDisplay-Italic.ttf` | OFL-1.1 |
| `library_dm_serif_display_dmserifdisplay_regular` | `DM_Serif_Display/DMSerifDisplay-Regular.ttf` | OFL-1.1 |
| `library_exo_2_exo2_italic_variablefont_wght` | `Exo_2/Exo2-Italic-VariableFont_wght.ttf` | OFL-1.1 |
| `library_exo_2_exo2_variablefont_wght` | `Exo_2/Exo2-VariableFont_wght.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_black` | `Exo_2/static/Exo2-Black.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_blackitalic` | `Exo_2/static/Exo2-BlackItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_bold` | `Exo_2/static/Exo2-Bold.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_bolditalic` | `Exo_2/static/Exo2-BoldItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_extrabold` | `Exo_2/static/Exo2-ExtraBold.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_extrabolditalic` | `Exo_2/static/Exo2-ExtraBoldItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_extralight` | `Exo_2/static/Exo2-ExtraLight.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_extralightitalic` | `Exo_2/static/Exo2-ExtraLightItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_italic` | `Exo_2/static/Exo2-Italic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_light` | `Exo_2/static/Exo2-Light.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_lightitalic` | `Exo_2/static/Exo2-LightItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_medium` | `Exo_2/static/Exo2-Medium.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_mediumitalic` | `Exo_2/static/Exo2-MediumItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_regular` | `Exo_2/static/Exo2-Regular.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_semibold` | `Exo_2/static/Exo2-SemiBold.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_semibolditalic` | `Exo_2/static/Exo2-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_thin` | `Exo_2/static/Exo2-Thin.ttf` | OFL-1.1 |
| `library_exo_2_static_exo2_thinitalic` | `Exo_2/static/Exo2-ThinItalic.ttf` | OFL-1.1 |
| `library_fraunces_fraunces_italic_variablefont_soft_wonk_opsz_wght` | `Fraunces/Fraunces-Italic-VariableFont_SOFT,WONK,opsz,wght.ttf` | OFL-1.1 |
| `library_fraunces_fraunces_variablefont_soft_wonk_opsz_wght` | `Fraunces/Fraunces-VariableFont_SOFT,WONK,opsz,wght.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_black` | `Fraunces/static/Fraunces_72pt-Black.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_blackitalic` | `Fraunces/static/Fraunces_72pt-BlackItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_bold` | `Fraunces/static/Fraunces_72pt-Bold.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_bolditalic` | `Fraunces/static/Fraunces_72pt-BoldItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_italic` | `Fraunces/static/Fraunces_72pt-Italic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_light` | `Fraunces/static/Fraunces_72pt-Light.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_lightitalic` | `Fraunces/static/Fraunces_72pt-LightItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_regular` | `Fraunces/static/Fraunces_72pt-Regular.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_semibold` | `Fraunces/static/Fraunces_72pt-SemiBold.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_semibolditalic` | `Fraunces/static/Fraunces_72pt-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_thin` | `Fraunces/static/Fraunces_72pt-Thin.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_thinitalic` | `Fraunces/static/Fraunces_72pt-ThinItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_black` | `Fraunces/static/Fraunces_72pt_Soft-Black.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_blackitalic` | `Fraunces/static/Fraunces_72pt_Soft-BlackItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_bold` | `Fraunces/static/Fraunces_72pt_Soft-Bold.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_bolditalic` | `Fraunces/static/Fraunces_72pt_Soft-BoldItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_italic` | `Fraunces/static/Fraunces_72pt_Soft-Italic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_light` | `Fraunces/static/Fraunces_72pt_Soft-Light.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_lightitalic` | `Fraunces/static/Fraunces_72pt_Soft-LightItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_regular` | `Fraunces/static/Fraunces_72pt_Soft-Regular.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_semibold` | `Fraunces/static/Fraunces_72pt_Soft-SemiBold.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_semibolditalic` | `Fraunces/static/Fraunces_72pt_Soft-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_thin` | `Fraunces/static/Fraunces_72pt_Soft-Thin.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_soft_thinitalic` | `Fraunces/static/Fraunces_72pt_Soft-ThinItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_black` | `Fraunces/static/Fraunces_72pt_SuperSoft-Black.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_blackitalic` | `Fraunces/static/Fraunces_72pt_SuperSoft-BlackItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_bold` | `Fraunces/static/Fraunces_72pt_SuperSoft-Bold.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_bolditalic` | `Fraunces/static/Fraunces_72pt_SuperSoft-BoldItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_italic` | `Fraunces/static/Fraunces_72pt_SuperSoft-Italic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_light` | `Fraunces/static/Fraunces_72pt_SuperSoft-Light.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_lightitalic` | `Fraunces/static/Fraunces_72pt_SuperSoft-LightItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_regular` | `Fraunces/static/Fraunces_72pt_SuperSoft-Regular.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_semibold` | `Fraunces/static/Fraunces_72pt_SuperSoft-SemiBold.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_semibolditalic` | `Fraunces/static/Fraunces_72pt_SuperSoft-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_thin` | `Fraunces/static/Fraunces_72pt_SuperSoft-Thin.ttf` | OFL-1.1 |
| `library_fraunces_static_fraunces_72pt_supersoft_thinitalic` | `Fraunces/static/Fraunces_72pt_SuperSoft-ThinItalic.ttf` | OFL-1.1 |
| `library_fredoka_fredoka_variablefont_wdth_wght` | `Fredoka/Fredoka-VariableFont_wdth,wght.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_bold` | `Fredoka/static/Fredoka-Bold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_light` | `Fredoka/static/Fredoka-Light.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_medium` | `Fredoka/static/Fredoka-Medium.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_regular` | `Fredoka/static/Fredoka-Regular.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semibold` | `Fredoka/static/Fredoka-SemiBold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_condensed_bold` | `Fredoka/static/Fredoka_Condensed-Bold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_condensed_light` | `Fredoka/static/Fredoka_Condensed-Light.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_condensed_medium` | `Fredoka/static/Fredoka_Condensed-Medium.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_condensed_regular` | `Fredoka/static/Fredoka_Condensed-Regular.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_condensed_semibold` | `Fredoka/static/Fredoka_Condensed-SemiBold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_expanded_bold` | `Fredoka/static/Fredoka_Expanded-Bold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_expanded_light` | `Fredoka/static/Fredoka_Expanded-Light.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_expanded_medium` | `Fredoka/static/Fredoka_Expanded-Medium.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_expanded_regular` | `Fredoka/static/Fredoka_Expanded-Regular.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_expanded_semibold` | `Fredoka/static/Fredoka_Expanded-SemiBold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semicondensed_bold` | `Fredoka/static/Fredoka_SemiCondensed-Bold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semicondensed_light` | `Fredoka/static/Fredoka_SemiCondensed-Light.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semicondensed_medium` | `Fredoka/static/Fredoka_SemiCondensed-Medium.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semicondensed_regular` | `Fredoka/static/Fredoka_SemiCondensed-Regular.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semicondensed_semibold` | `Fredoka/static/Fredoka_SemiCondensed-SemiBold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semiexpanded_bold` | `Fredoka/static/Fredoka_SemiExpanded-Bold.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semiexpanded_light` | `Fredoka/static/Fredoka_SemiExpanded-Light.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semiexpanded_medium` | `Fredoka/static/Fredoka_SemiExpanded-Medium.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semiexpanded_regular` | `Fredoka/static/Fredoka_SemiExpanded-Regular.ttf` | OFL-1.1 |
| `library_fredoka_static_fredoka_semiexpanded_semibold` | `Fredoka/static/Fredoka_SemiExpanded-SemiBold.ttf` | OFL-1.1 |
| `library_gaegu_gaegu_regular` | `Gaegu/Gaegu-Regular.ttf` | OFL-1.1 |
| `library_great_vibes_greatvibes_regular` | `Great_Vibes/GreatVibes-Regular.ttf` | OFL-1.1 |
| `great_vibes_regular` | `GreatVibes-Regular.ttf` | OFL-1.1 |
| `library_hachi_maru_pop_hachimarupop_regular` | `Hachi_Maru_Pop/HachiMaruPop-Regular.ttf` | OFL-1.1 |
| `instrument_serif_italic` | `InstrumentSerif-Italic.ttf` | OFL-1.1 |
| `library_im_fell_english_imfeenrm28p` | `IM_Fell_English/IMFeENrm28P.ttf` | OFL-1.1 |
| `library_inter_inter_italic_variablefont_opsz_wght` | `Inter/Inter-Italic-VariableFont_opsz,wght.ttf` | OFL-1.1 |
| `library_inter_inter_variablefont_opsz_wght` | `Inter/Inter-VariableFont_opsz,wght.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_black` | `Inter/static/Inter_18pt-Black.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_blackitalic` | `Inter/static/Inter_18pt-BlackItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_bold` | `Inter/static/Inter_18pt-Bold.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_bolditalic` | `Inter/static/Inter_18pt-BoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_extrabold` | `Inter/static/Inter_18pt-ExtraBold.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_extrabolditalic` | `Inter/static/Inter_18pt-ExtraBoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_extralight` | `Inter/static/Inter_18pt-ExtraLight.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_extralightitalic` | `Inter/static/Inter_18pt-ExtraLightItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_italic` | `Inter/static/Inter_18pt-Italic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_light` | `Inter/static/Inter_18pt-Light.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_lightitalic` | `Inter/static/Inter_18pt-LightItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_medium` | `Inter/static/Inter_18pt-Medium.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_mediumitalic` | `Inter/static/Inter_18pt-MediumItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_regular` | `Inter/static/Inter_18pt-Regular.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_semibold` | `Inter/static/Inter_18pt-SemiBold.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_semibolditalic` | `Inter/static/Inter_18pt-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_thin` | `Inter/static/Inter_18pt-Thin.ttf` | OFL-1.1 |
| `library_inter_static_inter_18pt_thinitalic` | `Inter/static/Inter_18pt-ThinItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_black` | `Inter/static/Inter_24pt-Black.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_blackitalic` | `Inter/static/Inter_24pt-BlackItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_bold` | `Inter/static/Inter_24pt-Bold.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_bolditalic` | `Inter/static/Inter_24pt-BoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_extrabold` | `Inter/static/Inter_24pt-ExtraBold.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_extrabolditalic` | `Inter/static/Inter_24pt-ExtraBoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_extralight` | `Inter/static/Inter_24pt-ExtraLight.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_extralightitalic` | `Inter/static/Inter_24pt-ExtraLightItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_italic` | `Inter/static/Inter_24pt-Italic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_light` | `Inter/static/Inter_24pt-Light.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_lightitalic` | `Inter/static/Inter_24pt-LightItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_medium` | `Inter/static/Inter_24pt-Medium.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_mediumitalic` | `Inter/static/Inter_24pt-MediumItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_regular` | `Inter/static/Inter_24pt-Regular.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_semibold` | `Inter/static/Inter_24pt-SemiBold.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_semibolditalic` | `Inter/static/Inter_24pt-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_thin` | `Inter/static/Inter_24pt-Thin.ttf` | OFL-1.1 |
| `library_inter_static_inter_24pt_thinitalic` | `Inter/static/Inter_24pt-ThinItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_black` | `Inter/static/Inter_28pt-Black.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_blackitalic` | `Inter/static/Inter_28pt-BlackItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_bold` | `Inter/static/Inter_28pt-Bold.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_bolditalic` | `Inter/static/Inter_28pt-BoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_extrabold` | `Inter/static/Inter_28pt-ExtraBold.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_extrabolditalic` | `Inter/static/Inter_28pt-ExtraBoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_extralight` | `Inter/static/Inter_28pt-ExtraLight.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_extralightitalic` | `Inter/static/Inter_28pt-ExtraLightItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_italic` | `Inter/static/Inter_28pt-Italic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_light` | `Inter/static/Inter_28pt-Light.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_lightitalic` | `Inter/static/Inter_28pt-LightItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_medium` | `Inter/static/Inter_28pt-Medium.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_mediumitalic` | `Inter/static/Inter_28pt-MediumItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_regular` | `Inter/static/Inter_28pt-Regular.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_semibold` | `Inter/static/Inter_28pt-SemiBold.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_semibolditalic` | `Inter/static/Inter_28pt-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_thin` | `Inter/static/Inter_28pt-Thin.ttf` | OFL-1.1 |
| `library_inter_static_inter_28pt_thinitalic` | `Inter/static/Inter_28pt-ThinItalic.ttf` | OFL-1.1 |
| `inter_bold` | `Inter-Bold.ttf` | OFL-1.1 |
| `inter_medium` | `Inter-Medium.ttf` | OFL-1.1 |
| `library_italianno_italianno_regular` | `Italianno/Italianno-Regular.ttf` | OFL-1.1 |
| `italianno_regular` | `Italianno-Regular.ttf` | OFL-1.1 |
| `library_kalam_kalam_bold` | `Kalam/Kalam-Bold.ttf` | OFL-1.1 |
| `library_kalam_kalam_light` | `Kalam/Kalam-Light.ttf` | OFL-1.1 |
| `library_kalam_kalam_regular` | `Kalam/Kalam-Regular.ttf` | OFL-1.1 |
| `library_league_spartan_leaguespartan_variablefont_wght` | `League_Spartan/LeagueSpartan-VariableFont_wght.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_black` | `League_Spartan/static/LeagueSpartan-Black.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_bold` | `League_Spartan/static/LeagueSpartan-Bold.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_extrabold` | `League_Spartan/static/LeagueSpartan-ExtraBold.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_extralight` | `League_Spartan/static/LeagueSpartan-ExtraLight.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_light` | `League_Spartan/static/LeagueSpartan-Light.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_medium` | `League_Spartan/static/LeagueSpartan-Medium.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_regular` | `League_Spartan/static/LeagueSpartan-Regular.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_semibold` | `League_Spartan/static/LeagueSpartan-SemiBold.ttf` | OFL-1.1 |
| `library_league_spartan_static_leaguespartan_thin` | `League_Spartan/static/LeagueSpartan-Thin.ttf` | OFL-1.1 |
| `library_lilita_one_lilitaone_regular` | `Lilita_One/LilitaOne-Regular.ttf` | OFL-1.1 |
| `library_lobster_lobster_regular` | `Lobster/Lobster-Regular.ttf` | OFL-1.1 |
| `manrope_extra_bold` | `Manrope-ExtraBold.ttf` | OFL-1.1 |
| `manrope_medium` | `Manrope-Medium.ttf` | OFL-1.1 |
| `library_mochiy_pop_one_mochiypopone_regular` | `Mochiy_Pop_One/MochiyPopOne-Regular.ttf` | OFL-1.1 |
| `library_montserrat_montserrat_italic_variablefont_wght` | `Montserrat/Montserrat-Italic-VariableFont_wght.ttf` | OFL-1.1 |
| `library_montserrat_montserrat_variablefont_wght` | `Montserrat/Montserrat-VariableFont_wght.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_black` | `Montserrat/static/Montserrat-Black.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_blackitalic` | `Montserrat/static/Montserrat-BlackItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_bold` | `Montserrat/static/Montserrat-Bold.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_bolditalic` | `Montserrat/static/Montserrat-BoldItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_extrabold` | `Montserrat/static/Montserrat-ExtraBold.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_extrabolditalic` | `Montserrat/static/Montserrat-ExtraBoldItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_extralight` | `Montserrat/static/Montserrat-ExtraLight.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_extralightitalic` | `Montserrat/static/Montserrat-ExtraLightItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_italic` | `Montserrat/static/Montserrat-Italic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_light` | `Montserrat/static/Montserrat-Light.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_lightitalic` | `Montserrat/static/Montserrat-LightItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_medium` | `Montserrat/static/Montserrat-Medium.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_mediumitalic` | `Montserrat/static/Montserrat-MediumItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_regular` | `Montserrat/static/Montserrat-Regular.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_semibold` | `Montserrat/static/Montserrat-SemiBold.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_semibolditalic` | `Montserrat/static/Montserrat-SemiBoldItalic.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_thin` | `Montserrat/static/Montserrat-Thin.ttf` | OFL-1.1 |
| `library_montserrat_static_montserrat_thinitalic` | `Montserrat/static/Montserrat-ThinItalic.ttf` | OFL-1.1 |
| `montserrat_bold` | `Montserrat-Bold.ttf` | OFL-1.1 |
| `montserrat_extra_bold` | `Montserrat-ExtraBold.ttf` | OFL-1.1 |
| `library_orbitron_orbitron_variablefont_wght` | `Orbitron/Orbitron-VariableFont_wght.ttf` | OFL-1.1 |
| `library_orbitron_static_orbitron_black` | `Orbitron/static/Orbitron-Black.ttf` | OFL-1.1 |
| `library_orbitron_static_orbitron_bold` | `Orbitron/static/Orbitron-Bold.ttf` | OFL-1.1 |
| `library_orbitron_static_orbitron_extrabold` | `Orbitron/static/Orbitron-ExtraBold.ttf` | OFL-1.1 |
| `library_orbitron_static_orbitron_medium` | `Orbitron/static/Orbitron-Medium.ttf` | OFL-1.1 |
| `library_orbitron_static_orbitron_regular` | `Orbitron/static/Orbitron-Regular.ttf` | OFL-1.1 |
| `library_orbitron_static_orbitron_semibold` | `Orbitron/static/Orbitron-SemiBold.ttf` | OFL-1.1 |
| `library_outfit_outfit_variablefont_wght` | `Outfit/Outfit-VariableFont_wght.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_black` | `Outfit/static/Outfit-Black.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_bold` | `Outfit/static/Outfit-Bold.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_extrabold` | `Outfit/static/Outfit-ExtraBold.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_extralight` | `Outfit/static/Outfit-ExtraLight.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_light` | `Outfit/static/Outfit-Light.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_medium` | `Outfit/static/Outfit-Medium.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_regular` | `Outfit/static/Outfit-Regular.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_semibold` | `Outfit/static/Outfit-SemiBold.ttf` | OFL-1.1 |
| `library_outfit_static_outfit_thin` | `Outfit/static/Outfit-Thin.ttf` | OFL-1.1 |
| `parisienne_regular` | `Parisienne-Regular.ttf` | OFL-1.1 |
| `library_permanent_marker_permanentmarker_regular` | `Permanent_Marker/PermanentMarker-Regular.ttf` | Apache-2.0 |
| `library_pinyon_script_pinyonscript_regular` | `Pinyon_Script/PinyonScript-Regular.ttf` | OFL-1.1 |
| `library_playfair_display_playfairdisplay_italic_variablefont_wght` | `Playfair_Display/PlayfairDisplay-Italic-VariableFont_wght.ttf` | OFL-1.1 |
| `library_playfair_display_playfairdisplay_variablefont_wght` | `Playfair_Display/PlayfairDisplay-VariableFont_wght.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_black` | `Playfair_Display/static/PlayfairDisplay-Black.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_blackitalic` | `Playfair_Display/static/PlayfairDisplay-BlackItalic.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_bold` | `Playfair_Display/static/PlayfairDisplay-Bold.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_bolditalic` | `Playfair_Display/static/PlayfairDisplay-BoldItalic.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_extrabold` | `Playfair_Display/static/PlayfairDisplay-ExtraBold.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_extrabolditalic` | `Playfair_Display/static/PlayfairDisplay-ExtraBoldItalic.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_italic` | `Playfair_Display/static/PlayfairDisplay-Italic.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_medium` | `Playfair_Display/static/PlayfairDisplay-Medium.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_mediumitalic` | `Playfair_Display/static/PlayfairDisplay-MediumItalic.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_regular` | `Playfair_Display/static/PlayfairDisplay-Regular.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_semibold` | `Playfair_Display/static/PlayfairDisplay-SemiBold.ttf` | OFL-1.1 |
| `library_playfair_display_static_playfairdisplay_semibolditalic` | `Playfair_Display/static/PlayfairDisplay-SemiBoldItalic.ttf` | OFL-1.1 |
| `playfair_display_bold` | `PlayfairDisplay-Bold.ttf` | OFL-1.1 |
| `playfair_display_semibold` | `PlayfairDisplay-SemiBold.ttf` | OFL-1.1 |
| `poppins_extra_bold` | `Poppins-ExtraBold.ttf` | OFL-1.1 |
| `poppins_semibold` | `Poppins-SemiBold.ttf` | OFL-1.1 |
| `rajdhani_bold` | `Rajdhani-Bold.ttf` | OFL-1.1 |
| `rajdhani_semibold` | `Rajdhani-SemiBold.ttf` | OFL-1.1 |
| `library_rampart_one_rampartone_regular` | `Rampart_One/RampartOne-Regular.ttf` | OFL-1.1 |
| `roboto_bold` | `Roboto-Bold.ttf` | OFL-1.1 |
| `library_rubik_mono_one_rubikmonoone_regular` | `Rubik_Mono_One/RubikMonoOne-Regular.ttf` | OFL-1.1 |
| `library_russo_one_russoone_regular` | `Russo_One/RussoOne-Regular.ttf` | OFL-1.1 |
| `library_space_grotesk_spacegrotesk_variablefont_wght` | `Space_Grotesk/SpaceGrotesk-VariableFont_wght.ttf` | OFL-1.1 |
| `library_space_grotesk_static_spacegrotesk_bold` | `Space_Grotesk/static/SpaceGrotesk-Bold.ttf` | OFL-1.1 |
| `library_space_grotesk_static_spacegrotesk_light` | `Space_Grotesk/static/SpaceGrotesk-Light.ttf` | OFL-1.1 |
| `library_space_grotesk_static_spacegrotesk_medium` | `Space_Grotesk/static/SpaceGrotesk-Medium.ttf` | OFL-1.1 |
| `library_space_grotesk_static_spacegrotesk_regular` | `Space_Grotesk/static/SpaceGrotesk-Regular.ttf` | OFL-1.1 |
| `library_space_grotesk_static_spacegrotesk_semibold` | `Space_Grotesk/static/SpaceGrotesk-SemiBold.ttf` | OFL-1.1 |
| `space_grotesk_bold` | `SpaceGrotesk-Bold.ttf` | OFL-1.1 |
| `space_grotesk_medium` | `SpaceGrotesk-Medium.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_black` | `Unbounded/static/Unbounded-Black.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_bold` | `Unbounded/static/Unbounded-Bold.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_extrabold` | `Unbounded/static/Unbounded-ExtraBold.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_extralight` | `Unbounded/static/Unbounded-ExtraLight.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_light` | `Unbounded/static/Unbounded-Light.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_medium` | `Unbounded/static/Unbounded-Medium.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_regular` | `Unbounded/static/Unbounded-Regular.ttf` | OFL-1.1 |
| `library_unbounded_static_unbounded_semibold` | `Unbounded/static/Unbounded-SemiBold.ttf` | OFL-1.1 |
| `library_unbounded_unbounded_variablefont_wght` | `Unbounded/Unbounded-VariableFont_wght.ttf` | OFL-1.1 |
| `library_yusei_magic_yuseimagic_regular` | `Yusei_Magic/YuseiMagic-Regular.ttf` | OFL-1.1 |
