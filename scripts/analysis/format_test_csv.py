



import argparse

import csv

import subprocess

import sys





parser = argparse.ArgumentParser(

    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter

)

parser.add_argument("--log-url", type=str, default="", help="URL of raw logs")

parser.add_argument("file", help="pytest CSV file to format")

args = parser.parse_args()



out = csv.writer(sys.stdout, dialect="excel")

hash = subprocess.check_output(

    "git rev-parse HEAD".split(" "), encoding="utf-8"

).rstrip()



out.writerow([hash, args.log_url, ""])



with open(args.file) as f:

    reader = csv.DictReader(f)

    for row in reader:

        if row["status"] not in {"failed", "error"}:

            continue

        msg = row["message"].split("\n")[0]

        msg.replace(

            " - erroring out! It's likely that this is caused by data-dependent control flow or similar.",

            "",

        )

        msg.replace("\t", " ")

                                                                         

                                                          

        name = row["name"].replace("test_make_fx_symbolic_exhaustive_", "")

        out.writerow([name, msg, ""])

