# freMTPL2: Schadenhäufigkeit und Risikoprämie

Eine reproduzierbare Python-Analyse eines französischen Kfz-Haftpflichtportfolios. Verglichen werden Poisson-GLM, Spline-GAM und Histogramm-Boosting sowie Modelle für die Schadenhöhe.

## Ergebnisse ansehen

Zum Lesen ist keine Installation nötig:

- [Ergebnisse](docs/ergebnisse.md): berechnete Kennzahlen des Modellvergleichs.
- [Begleitpaper als PDF](paper/begleitpaper.pdf): Methoden, Ergebnisse und Einordnung.
- [Fachvortrag](slides/README.md): Folien und Sprechernotizen.
- [Fachliche Dokumentation](docs/eda.md): Einstieg über die explorative Datenanalyse; anschließend [Frequenzmodelle](docs/frequenzmodelle.md), [Schadenhöhe](docs/schadenhoehe_risikopraemie.md) und [aktuarische Einordnung](docs/aktuarische_einordnung.md).

Die vor der Evaluation gewählte Kombination aus Boosting-Frequenz und konstanter mittlerer Schadenhöhe senkt die Verlustdeviance gegenüber der Interceptbasis um **9,80 %**. Die Studie liefert keinen einsatzfertigen Versicherungstarif. Historische französische Schadenbeträge sind keine heutigen deutschen Schadenkosten; starke Segmentabweichungen und große Einzelschäden begrenzen die Übertragbarkeit.

## Analyse ausführen

Voraussetzungen: **Git, Python 3.12 (64 Bit)** und Internetzugang für Pakete und den ersten Datendownload. Geprüft wurde Windows x64. Alle Befehle im Projektordner ausführen, für eine vollständige Reproduktion in einem frischen Clone:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe scripts/reproduce.py --fresh
.\.venv\Scripts\python.exe scripts/build_results.py --check
```

Der Ablauf lädt und prüft die Quelldaten, berechnet die Kernanalyse und führt die Notebooks 01–05 aus. Ein dokumentierter Referenzlauf benötigte rund **28 Minuten** und bis zu **2,45 GiB** abgetasteten Prozessspeicher; der Bedarf hängt vom Rechner ab. `--fresh` verlangt leere Analysecaches und löscht keine vorhandenen Daten.

Rohdaten, Modelle, Vorhersagen, Logs und ausgeführte Notebookkopien bleiben lokal unter `data/`. Die Berechnung aktualisiert aggregierte Ergebnisse unter `reports/`. Einzelbefehle, optionale Erweiterungen und Details stehen in der [Reproduktionsanleitung](docs/reproduktion.md) und der [Notebookanleitung](notebooks/README.md). Linux/macOS wurden nicht geprüft; dort dient [requirements.txt](requirements.txt) als Ausgangspunkt.

## Aufbau

| Ordner | Inhalt |
|---|---|
| `notebooks/` | Analyse in sieben Schritten; 06 und 07 sind optionale Erweiterungen |
| `src/`, `config/` | Berechnung und festgelegte Analyseprotokolle |
| `scripts/`, `tests/` | Ausführung, Ergebnisaufbereitung und Prüfungen |
| `docs/`, `reports/` | Erläuterungen, aggregierte Ergebnisse und aktuelle Abbildungen |
| `paper/`, `slides/` | Begleitpaper und Vortrag mit Quellen |

Der optionale [CTGAN-Pilot](docs/synthetische_trainingsdaten.md) benötigt eine separate Umgebung und gehört nicht zum Kernlauf.

## Daten und Lizenz

Die Analyse verwendet **CASdatasets 1.2-1**, festgelegt auf [Commit 227fb56](https://github.com/dutangc/CASdatasets/commit/227fb56b8734bdb7c0327a41180e01d2ddaeaf26). Quelle, Prüfsummen und Einheiten stehen im [Quellenmanifest](reports/s0/source_manifest.json) und [Datenvertrag](config/data_contract.json). Gezählt werden erfasste positive Schadenzeilen, nicht sämtliche gemeldeten Schäden. Details zu Aufteilung und Aussagegrenzen: [Validierung](docs/validierung.md).

Projektcode: [MIT-Lizenz](LICENSE). Quelldaten haben eigene Nutzungsbedingungen, siehe Quellenmanifest; die Projektlizenz gilt nicht automatisch für die Daten. Rohdaten werden nicht mitgeliefert. Private Unterlagen, lokale Python-Umgebungen und Daten sind über `.gitignore` ausgeschlossen. Zur Weitergabe einen Git-Clone oder ein Archiv der versionierten Dateien verwenden, nicht den gesamten lokalen Arbeitsordner.
