# segcompare – KI- vs. händische Segmentierung vergleichen

Werkzeug für die Auswertung, **wie gut eine KI-Segmentierung im Vergleich zur
händischen Segmentierung** desselben CTs ist. Es berechnet je Fall und je
Struktur (z. B. „Hüftbein links“) die üblichen Übereinstimmungsmaße, fasst sie
statistisch zusammen und erzeugt farbige 3D-Abweichungskarten.

> Prototyp für eine Doktorarbeit im Bereich medizinischer 3D-Druck.
> Entwickelt und getestet nur mit **öffentlichen, anonymisierten Daten**
> (PENGWIN-Challenge, NCI IDC AIMI). Keine Patientendaten im Repository.

![3D-Abweichungskarte: linkes Hüftbein, KI-Oberfläche eingefärbt nach Abstand zur händischen Segmentierung](docs/abweichungskarte.jpg)

*Linkes Hüftbein (PENGWIN-Fall 004): Oberfläche der KI-Segmentierung (TotalSegmentator),
eingefärbt nach ihrem Abstand zur händischen – rot = KI zu groß, blau = zu klein.
Die Maus zeigt den Abstand an jeder Stelle.*

## Auf einen Blick

Erste Ergebnisse (Funktionstest, wenige Fälle – Details [unten](#erstes-ergebnis-prototyp-3-pengwin-fälle-2026-12-09)):

1. **Beckenfrakturen (PENGWIN, 3 Fälle):** Knochen insgesamt gut getroffen (Dice 0,93,
   HD95 1,5–2,2 mm), aber systematisch etwa 0,6 mm zu „dick“ (+8–13 % Volumen).
2. **Fragmente:** Die KI übersieht kein Bruchstück, trennt aber nur 1 von 10
   Nebenfragmenten vom Hauptstück – im Dice unsichtbar, für ein gedrucktes
   Repositionsmodell entscheidend.
3. **581 Paare KI vs. vom Radiologen korrigierte KI (AIMI):** Organe übernimmt der
   Mensch fast unverändert (Dice ≈ 0,99–1,0), Tumoren/Läsionen deutlich weniger
   (Median 0,59–0,88) – und dort sind sich auch zwei Menschen uneinig.

## Was gemessen wird

| Maß | Bedeutung | Ideal |
|---|---|---|
| **Dice** | Überlappung der Volumina: 2·\|A∩B\| / (\|A\|+\|B\|) | 1 |
| **Jaccard** | Schnitt durch Vereinigung (strenger als Dice) | 1 |
| **Oberflächen-Dice (NSD)** | Anteil der Oberfläche, der innerhalb der Toleranz (Standard 1 mm) liegt | 1 |
| **HD95** | Abweichung, die 95 % der Oberflächenpunkte unterschreiten (mm, symmetrisch) | 0 |
| **HD max** | größte Oberflächenabweichung (mm) – sehr ausreißerempfindlich | 0 |
| **ASSD** | mittlerer symmetrischer Oberflächenabstand (mm) | 0 |
| **Volumendifferenz** | (KI − händisch) / händisch in % – positiv = KI zu groß | 0 |

Oberflächenabstände werden zwischen den Mittelpunkten der Oberflächen-Voxel
gemessen (euklidische Distanztransformation, Voxelgröße in mm berücksichtigt,
auch bei dicken Schichten). Die Diskretisierung kann bis etwa eine halbe
Voxelbreite ausmachen. Alle Formeln stehen lesbar in
[`segcompare/metrics.py`](segcompare/metrics.py) und sind mit Kugeln getestet,
deren richtige Werte sich von Hand ausrechnen lassen.

**Warum mehrere Maße?** Ein großer Knochen erreicht fast immer Dice > 0,95 –
auch wenn die KI ein kleines, klinisch wichtiges Fragment übersieht. Das zeigt
erst der Oberflächenabstand (siehe Test
`test_missed_fragment_hides_in_dice_and_hd95_but_shows_in_max_distance`).
Empfehlungen zur Auswahl: *Metrics Reloaded* (Maier-Hein et al., Nature Methods 2024).

## Installation

Python 3.9 oder neuer:

```bash
git clone https://github.com/benjaminheinz01-dotcom/segcompare.git
cd segcompare
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Optional, um selbst KI-Segmentierungen mit TotalSegmentator zu erzeugen, siehe
`requirements-ki.txt`.

## Weboberfläche (ohne Kommandozeile)

```bash
.venv/bin/python -m segcompare.web
```

Öffnet `http://127.0.0.1:8766` im Browser. Dort:

1. Händische und KI-Segmentierungen in die zwei Felder ziehen (einzelne Dateien
   oder ganze Ordner). Die Seite zeigt sofort, welche Fälle ein Paar bilden.
2. Zuordnung wählen (mitgelieferte Datei oder eigene `.json`).
3. „Auswertung starten“ – Fortschritt je Fall, danach Bericht, 3D-Ansicht und
   CSV-Dateien direkt im Browser.

Der Server hört nur auf diesen Computer (127.0.0.1). Die hochgeladenen
Segmentierungen liegen während der Auswertung in einem temporären Ordner und
werden danach gelöscht; die Ergebnisse bleiben in `ergebnisse/web/<Zeitpunkt>/`.

## Benutzung

Händische und KI-Segmentierungen liegen in zwei Ordnern, **gleicher Dateiname =
gleicher Fall** (`.nii.gz`, `.mha`, `.nrrd` …). Eine Zuordnungsdatei sagt, welche
Label-Nummern zu welcher Struktur gehören – nötig, weil Mensch und KI
unterschiedlich nummerieren (siehe
[`mappings/pengwin_vs_totalsegmentator.json`](mappings/pengwin_vs_totalsegmentator.json)).

```bash
.venv/bin/python segcompare.py \
  --ref daten/pengwin/haendisch \
  --test daten/pengwin/ki \
  --mapping mappings/pengwin_vs_totalsegmentator.json \
  --tolerance 1 --maps --fragments
```

Ergebnis im Ordner `ergebnisse/`:

- `ergebnisse.csv` – eine Zeile je Fall und Struktur (Semikolon + Dezimalkomma, öffnet direkt in Excel)
- `bericht.html` – Zusammenfassung (Mittelwert ± SD, Median [IQR]) und Boxplots
- `abweichungskarten/*.ply` – Oberfläche der KI-Segmentierung, eingefärbt:
  **blau** = KI zu klein, **weiß** = übereinstimmend, **rot** = KI zu groß (Skala ±2 mm).
  Öffnen z. B. mit MeshLab, 3D Slicer oder Blender. Koordinaten in mm,
  Patientenrichtung (LPS: +x = links, +y = hinten, +z = Kopf).
- `ansicht_3d.html` – **drehbare 3D-Ansicht** aller Abweichungskarten (Doppelklick,
  läuft offline, eine einzige Datei zum Weitergeben): Fall und Struktur wählen,
  Ansicht vorne/hinten/…, Farbskala per Schieberegler, Maus über die Oberfläche
  zeigt den Abstand in mm, daneben Flächenanteile (± 1 mm / zu groß / zu klein)
  und die Messwerte aus `ergebnisse.csv`. Für die Anzeige wird das Netz auf
  40 000 Dreiecke reduziert und geglättet – die Messwerte stammen aus der
  vollen Auflösung. Für schon vorhandene Karten neu erzeugen:
  `.venv/bin/python -m segcompare.viewer ergebnisse/B_mit_S1`
- `fragmente.csv` (mit `--fragments`) – eine Zeile je händischem Fragment: Volumen,
  wie viel davon im KI-Knochen liegt, bestes KI-Teil und Status (siehe unten)

Liegen KI- und händische Segmentierung auf unterschiedlichen Voxelgittern, wird
die KI-Segmentierung automatisch angeglichen (nächster Nachbar) und das im
Bericht vermerkt.

## Fragment-Ebene (`--fragments`)

Bei einer Fraktur reicht „der Knochen stimmt zu 93 %“ nicht: Ein Fragment, das die
KI mit dem Hauptstück **verschmilzt**, lässt sich im gedruckten Modell nicht
reponieren – und fällt im Dice kaum auf. Deshalb wird jedes händische Fragment
(ein Label = ein Fragment) einzeln bewertet:

| Status | Bedeutung |
|---|---|
| **getrennt erkannt** | genau ein KI-Teil trifft das Fragment mit IoU > 0,5 |
| **verschmolzen** | liegt im KI-Knochen, aber in einem Teil, das hauptsächlich zu einem anderen Fragment gehört – Bruchlinie nicht erkannt |
| **unvollständig** | größtenteils abgedeckt, aber kein einzelnes KI-Teil passt (z. B. zerteilt) |
| **übersehen** | weniger als die Hälfte des Fragments liegt im KI-Knochen |

KI-Teile sind entweder ihre Labels (`"test_fragments": "labels"` in der
Zuordnungsdatei, für Modelle, die Fragmente nummerieren) oder – für Modelle wie
TotalSegmentator, die nur „den Knochen“ kennen – die zusammenhängenden Stücke
der KI-Maske (`"components"`, Standard; Stücke unter 0,1 ml gelten als Rauschen,
einstellbar mit `--min-fragment-ml`). KI-Teile außerhalb des Knochens zählen als
*zusätzlich*. Zusammenfassung: Fragment-F1 = 2·getrennt / (2·getrennt + nicht
getrennt + zusätzlich). Die IoU-Schwelle 0,5 stammt aus der Instanz-Zuordnung
der *Panoptic Quality* (Kirillov et al., CVPR 2019); oberhalb davon kann ein
Fragment höchstens einen Partner haben. Code: [`segcompare/fragments.py`](segcompare/fragments.py).

## Zweiter Datensatz: NCI IDC „AIMI“ (KI vs. korrigierte KI)

Öffentliche Daten, in denen zu **denselben Bildern** eine KI-Segmentierung (nnU-Net)
und eine **von Radiologen oder Laien korrigierte Fassung** vorliegen – 581 Paare in
11 Aufgaben (Niere, Leber, Lunge, Rundherde, Prostata, Brust, Hirntumor; CT, MRT,
PET/CT). Quelle: [Zenodo 10.5281/zenodo.13244892](https://zenodo.org/records/13244892),
CC BY 4.0, ca. 690 MB, Format DICOM-SEG.

```bash
# 1. herunterladen und entpacken nach daten/aimi/roh/<aufgabe>/
# 2. DICOM-SEG -> NIfTI, Paare bilden, Zuordnungsdateien schreiben
.venv/bin/python scripts/aimi_prepare.py daten/aimi/roh daten/aimi/nifti
# 3. segcompare für jede Aufgabe und Prüfergruppe (Radiologe/Laie)
.venv/bin/python scripts/aimi_run.py daten/aimi/nifti ergebnisse/aimi
# 4. eine Übersichtsseite über alles
.venv/bin/python scripts/aimi_summary.py ergebnisse/aimi daten/aimi/nifti/uebersicht.csv
```

`segcompare/dicomseg.py` liest DICOM-SEG ohne Zusatzbibliothek (nur pydicom) und
legt KI und Korrektur auf ein gemeinsames Raster, das die Schichten beider abdeckt.
Liegen sie auf verschiedenen Rastern (andere Pixelgröße, gespiegelte Achsen – bei
gut der Hälfte der Paare der Fall), wird per nächstem Nachbarn angeglichen.

**Vorsicht bei der Deutung:** Die Referenz ist die *nachgebesserte KI*, keine
unabhängige händische Segmentierung. Gemessen wird, wie stark der Mensch eingreifen
musste. Fälle, die ohne Änderung akzeptiert wurden, haben keine Korrektur und fehlen.

**Ergebnis (Auswahl, Dice Median [IQR]):**

| Aufgabe | Struktur | Prüfer | n | Dice |
|---|---|---|---|---|
| Hirntumor (MRT) | Tumor gesamt | Radiologe | 55 | 1,000 [0,994–1,000] |
| Niere (CT) | Niere | Radiologe | 31 | 0,997 [0,990–1,000] |
| Brust (MRT) | Brust | Radiologe | 92 | 1,000 [1,000–1,000] |
| Brust (MRT) | Drüsengewebe | Radiologe | 92 | 0,933 [0,734–0,996] |
| Brust (MRT) | Tumor/Läsion | Radiologe | 92 | 0,590 [0,130–0,909] |
| Brust (PET/CT) | FDG-Tumor | Radiologe | 7 | 0,000 [0,000–0,389] |
| Brust (PET/CT) | FDG-Tumor | **Radiologe vs. Laie** | 4 | 0,475 [0,405–0,613] |
| Leber (CT) | Leber | **Radiologe vs. Laie** | 3 | 0,991 [0,976–0,994] |

Ganze Organe werden fast unverändert übernommen; bei Läsionen greift der Mensch
stark ein (im Brust-PET/CT fand die KI 4 von 7 Tumoren gar nicht). Die Zeilen
„Radiologe vs. Laie“ vergleichen zwei menschliche Korrekturen desselben Bildes:
Bei Läsionen sind sich auch Menschen uneinig – ein erster, kleiner Maßstab für
die Inter-Rater-Variabilität.

## Statistik

**Im Bericht jeder Auswertung** (`bericht.html`, Tabelle `statistik.csv`):

- **Bland-Altman der Volumen** je Struktur, in ml und in % vom Mittelwert:
  mittlere Differenz KI − händisch (*Bias*) mit 95-%-Konfidenzintervall,
  Übereinstimmungsgrenzen (Bias ± 1,96 SD), Steigung (wächst der Fehler mit der
  Knochengröße? = proportionaler Fehler) und Diagramm. Dazu ein Satz zur Deutung.
- **Wilcoxon-Vorzeichen-Rang-Test**: Sind die KI-Volumen systematisch größer
  oder kleiner? Mit dem kleinstmöglichen p bei der vorhandenen Fallzahl.

**Zwei Auswertungen vergleichen** (z. B. zwei KI-Werkzeuge, alte/neue Version,
andere Einstellung – dieselben Fälle):

```bash
.venv/bin/python -m segcompare.vergleich ergebnisse/A_ohne_S1 ergebnisse/B_mit_S1 \
  --name-a "ohne S1" --name-b "mit S1" --out ergebnisse/vergleich_A_B
```

Ergibt `vergleich.html`/`vergleich.csv`: je Struktur und Messgröße (Dice,
Oberflächen-Dice, HD95, ASSD, |Volumendifferenz|) Mediane, „B besser in x/n
Fällen“, gepaarter Wilcoxon-Test und **Holm-korrigiertes p** (viele Tests auf
einmal), dazu Verlaufslinien je Fall.

## Tests

```bash
.venv/bin/python -m pytest
```

## Grenzen des Prototyps

- Die händische Segmentierung gilt als Referenz – sie ist aber selbst nicht
  fehlerfrei. Aussagekräftig wird der Vergleich erst mit der **Abweichung
  zwischen zwei Menschen** (Inter-Rater-Variabilität) als Maßstab.
- Der Fragment-F1 zählt auch unverletzte Knochen (ein Fragment = das ganze
  Hüftbein) mit; für Frakturaussagen besser die Nebenfragmente getrennt
  betrachten (siehe Ergebnis unten).
- Statistische Tests brauchen genug Fälle: Mit weniger als 6 Paaren kann der
  Wilcoxon-Test nie p < 0,05 erreichen; der Bericht weist darauf hin.

## Erstes Ergebnis (Prototyp, 3 PENGWIN-Fälle, 2026-12-09)

TotalSegmentator 2.4.0 (Modell „total“, normale Auflösung, Apple-GPU, 1,5–2 min pro Fall)
gegen die händischen PENGWIN-Segmentierungen, Mittelwert ± SD, n = 3:

| Struktur | Dice | Oberflächen-Dice (1 mm) | HD95 (mm) | ASSD (mm) | Volumendifferenz |
|---|---|---|---|---|---|
| Kreuzbein, KI **ohne** S1 | 0,814 ± 0,017 | 0,798 ± 0,026 | 8,38 ± 0,58 | 1,12 ± 0,05 | −13,9 ± 1,8 % |
| Kreuzbein, KI **mit** S1 | 0,925 ± 0,024 | 0,887 ± 0,034 | 2,19 ± 1,05 | 0,59 ± 0,08 | +8,4 ± 2,9 % |
| Hüftbein links | 0,933 ± 0,008 | 0,844 ± 0,016 | 1,54 ± 0,14 | 0,61 ± 0,05 | +12,3 ± 1,7 % |
| Hüftbein rechts | 0,931 ± 0,005 | 0,836 ± 0,001 | 1,69 ± 0,18 | 0,63 ± 0,02 | +12,8 ± 1,3 % |

Drei Lehren daraus:
1. **Definitionen angleichen, bevor man misst.** TotalSegmentator führt den
   obersten Kreuzbeinwirbel (S1) als eigene Klasse, PENGWIN zählt ihn zum
   Kreuzbein. Ohne Angleichung sieht die KI deutlich schlechter aus, als sie ist.
2. **Systematische Abweichung statt Zufallsfehler.** Die KI-Knochen sind
   durchgehend etwa 0,6 mm „dicker“ (+8–13 % Volumen, Abweichungskarte fast
   überall leicht rot). Das spricht für eine andere Grenzziehung an der
   Knochenoberfläche, nicht für Fehlerkennungen.
3. **Erkannt ja, getrennt nein.** Auf Fragment-Ebene (`--fragments`) liegt jedes
   der 19 händischen Fragmente zu ≥ 90 % im KI-Knochen – übersehen wird nichts.
   Von den 10 Nebenfragmenten (alle außer dem jeweils größten Stück) trennt die
   KI aber nur **eines** ab (Fall 006, Hüfte rechts, 11 ml); neun verschmilzt sie
   mit dem Hauptstück. Erwartbar, denn TotalSegmentator ist nicht auf Frakturen
   trainiert – genau diese Lücke müsste ein frakturfähiges Modell schließen.

   | Struktur | Fragmente | getrennt | verschmolzen | unvollständig | übersehen | Fragment-F1 |
   |---|---|---|---|---|---|---|
   | Kreuzbein | 8 | 2 | 5 | 1 | 0 | 0,40 |
   | Hüftbein links | 4 | 3 | 1 | 0 | 0 | 0,86 |
   | Hüftbein rechts | 7 | 4 | 3 | 0 | 0 | 0,73 |

**Ausreißer HD max (Kreuzbein, Fall 002: 18 mm):** Die KI zieht das Kreuzbein in einem
dünnen Zipfel 11 mm weiter nach unten als die händische Segmentierung (14 Schichten,
nur 0,46 ml, CT-Dichte im Median 51 HU statt 185 HU im übrigen Kreuzbein – also
überwiegend Weichgewebe). Eine kleine Übersegmentierung an der Kreuzbeinspitze:
im Dice unsichtbar, im HD max dominant. Deshalb wird HD95 statt HD max berichtet.

Nur 3 Fälle – das ist ein Funktionstest, keine belastbare Aussage.

## Datenquelle für die Entwicklung

PENGWIN Task 1 – Pelvic Fracture Segmentation on CT, Trainingsdaten,
<https://zenodo.org/records/10927452>, Lizenz CC BY 4.0.

## Lizenz

Code: MIT, siehe [LICENSE](LICENSE). Mitgelieferte three.js-Dateien
(`segcompare/vendor/`): MIT, © Three.js Authors, siehe [vendor/LICENSE](segcompare/vendor/LICENSE). Die Datensätze gehören ihren
jeweiligen Urhebern (Lizenzen oben) und liegen nicht im Repository.
