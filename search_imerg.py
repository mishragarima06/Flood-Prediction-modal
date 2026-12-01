
import earthaccess

# Authenticate using your NASA Earthdata account.
earthaccess.login()

# One-day pilot; change after confirming station coverage.
START_DATE = "2024-07-01"
END_DATE = "2024-07-02"

print("Searching NASA IMERG Final V07...")

granules = earthaccess.search_data(
    short_name="GPM_3IMERGHH",
    version="07",
    temporal=(START_DATE, END_DATE),
    count=1000
)

print("Granules found:", len(granules))

for granule in granules[:5]:
    print(granule)

if not granules:
    print(
        "No granules found. Verify the product name, "
        "version, dates, and Earthdata access."
    )
