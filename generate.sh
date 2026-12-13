#!/bin/sh
set -eu
test ! -e data/fhir || { echo "Use a fresh data directory"; exit 1; }
java -Xmx5g -Duser.timezone=UTC -jar "${1:-synthea.jar}" -s 321 -cs 501 -p "${2:-3500}" -r 20250101 -e 20250101 -a 55-90 -o false --exporter.baseDirectory=./data --exporter.years_of_history=10 --exporter.fhir.included_resources=Patient,Encounter,Condition --exporter.hospital.fhir.export=false --exporter.practitioner.fhir.export=false --exporter.pretty_print=false Massachusetts
