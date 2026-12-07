# Pen-Plotter Scan Registration
A4 quer (297 × 210 mm), ArUco DICT_4X4_50, IDs 0–3, 10 mm Kantenlänge, 8 mm Randabstand. Ursprung links oben, X rechts, Y unten. Markerzentren (mm): 0=(13,13), 1=(284,13), 2=(13,197), 3=(284,197).

## Installation
Python 3.10+ empfohlen. In einer frischen virtuellen Umgebung:
```
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
PDF bei 100 % drucken, keine automatische Seitenanpassung. Marker und je 2 mm umliegenden Bereich nicht beschreiben. Mit 300–600 DPI, ohne automatisches Zuschneiden, als PNG/TIFF/JPEG scannen. Bei mehrseitigen PDFs oder TIFFs vorher einzelne Bilder exportieren.

## Registrierung
```
python register.py scans/ --out output --dpi 300
```
Ein Einzelbild statt Ordner ist ebenfalls möglich. Ausgaben je Bild: registered.png (mit Markern), clean.png (Marker entfernt), report.json (Homographie und Marker-RMSE in mm). Alle vier Marker sind erforderlich. Ausgabe bei 300 DPI: 3508 × 2480 Pixel. Die DPI-Option bestimmt die Ausgabeauflösung, nicht die Eingangsdaten.

## Optional: Schriftposition korrigieren
Eine digitale Referenz der gleichen Zeichnung auf weissem A4-Hintergrund in exakt gleicher Ausgabegrösse exportieren (bei 300 DPI: 3508 × 2480). Keine Marker in der Referenz. Pro Aufruf gilt eine Referenz für alle Scans; bei unterschiedlichen Zeichnungen einzeln aufrufen.
```
python register.py scan.png --reference reference.png --out output --dpi 300 --max-shift-mm 15
```
Zusätzlich: corrected_candidate.png (verschobene Schrift), overlay.png (Referenz rot, korrigierte Schrift blau, Überlappung schwarz), report.json mit offset_mm (Ist minus Soll), match_score und at_search_boundary. Die Korrektur ist ein Kandidat, kein verifiziertes Ergebnis. Bei niedriger Übereinstimmung, mehrdeutigen Mustern oder Treffer am Suchrand manuell prüfen. Es wird nur die Translation der Schrift geschätzt, nicht deren Rotation, Skalierung oder lokale Verformung. Das Template Matching setzt ähnliche Strichformen voraus. Die Registrierung korrigiert dagegen auch Drehung und perspektivische Verzerrung des gesamten Scans. Druckerskalierung und lokale Scannerverzerrung werden nicht unabhängig gemessen. Die Bilder werden nicht überschrieben, solange ein separater Ausgabeordner verwendet wird. Bei wiederholten Aufrufen alten Ausgabeordner löschen oder neuen wählen, um alte Ergebnisse nicht zu verwechseln.

## Template erneut erzeugen
```
python make_template.py
```
