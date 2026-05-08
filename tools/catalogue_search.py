import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

OPAC_DETAIL_URL = "https://koha.bue.edu.eg:8081/cgi-bin/koha/opac-detail.pl"
TIMEOUT = 15


def extract_biblionumber(identifier: str) -> str | None:
    """Extracts the biblionumber from a BUE-OAI identifier (e.g. 'BUE-OAI:19488' = '19488')."""
    try:
        return identifier.split(":")[1].strip()
    except (IndexError, AttributeError):
        return None


@tool
def catalogue_search(identifier: str) -> str:
    """
    Checks real-time availability of a book in the BUE library using its
    OAI identifier (e.g. 'BUE-OAI:19488'). Returns location, call number,
    and whether the book is currently available or checked out.
    Use this when a user asks if a specific book is available.
    """
    biblionumber = extract_biblionumber(identifier)
    if not biblionumber:
        return (
            f"Invalid identifier format: '{identifier}'. Expected format: BUE-OAI:XXXX"
        )

    url = f"{OPAC_DETAIL_URL}?biblionumber={biblionumber}"

    try:
        response = requests.get(url, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as e:
        return f"Could not reach the BUE catalogue: {e}"

    soup = BeautifulSoup(response.text, "html.parser")

    # Extract title
    title_el = soup.select_one("h1.title")
    title = title_el.get_text(strip=True) if title_el else "Unknown"

    # Extract holdings rows
    rows = soup.select("#holdingst tbody tr")
    if not rows:
        return (
            f"No holdings found for this book in the catalogue.\nCatalogue link: {url}"
        )

    holdings = []
    for row in rows:
        # Location
        location_el = row.select_one("td.location")
        location = location_el.get_text(" ", strip=True) if location_el else ""

        # Call number
        call_el = row.select_one("td.call_no")
        call_number = (
            call_el.get_text(strip=True).split("(")[0].strip() if call_el else ""
        )

        # Status
        avail_el = row.select_one("span.item-status.available")
        unavail_el = row.select_one("span.item-status")
        if avail_el:
            status = "Available"
        elif unavail_el:
            status = unavail_el.get_text(strip=True)
        else:
            status = "Unknown"

        # Date due (if checked out)
        due_el = row.select_one("td.date_due")
        due = due_el.get_text(strip=True) if due_el else ""

        entry = f"  • {location} | Call no: {call_number} | Status: {status}"
        if due:
            entry += f" (due: {due})"
        holdings.append(entry)

    lines = (
        [
            f"Title: {title}",
            f"Holdings ({len(holdings)} cop{'y' if len(holdings) == 1 else 'ies'}):",
        ]
        + holdings
        + [f"\nCatalogue link: {url}"]
    )

    return "\n".join(lines)
