"""Visual audit labels refer to the first clear air gap, not exact finger contact."""
import csv
from v3_contact import sample

# Ambiguous windows are distinct from windows without a visible shot.
LABELS = [4,1,2,2,"unclear","off",2,3,"held","off","unclear",4,
          3,2,3,3,2,"held",2,"unclear",2,"off","unclear",2]

if __name__ == "__main__":
    with open("docs/contact_audit.csv","w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["index","clip","first_clear_gap_or_status"])
        for i,(r,label) in enumerate(zip(sample(),LABELS,strict=True)):
            w.writerow([i,r["path"],label])
