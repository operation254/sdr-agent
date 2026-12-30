# SDR Live Contact Verification API (v2.0.1)

A FastAPI service for B2B lead enrichment and live contact verification. It resolves company domains, extracts emails and US phone numbers, verifies DNS MX records, and checks social profiles using a prioritized fallback waterfall.

## Enrichment Waterfall

1. **Direct Website (`website_http`)**: Crawls common contact, about, team, and location pages, decodes Cloudflare-protected emails (`data-cfemail`), and parses JSON-LD structured data.
2. **JavaScript Rendering (`website_js`)**: Optional Playwright fallback (`domcontentloaded`) for JS-heavy storefronts.
3. **Google Search (`google_fallback`)**: Uses Serper (`SERPER_API_KEY`) or Google CSE (`GOOGLE_API_KEY` + `GOOGLE_CSE_ID`), with DuckDuckGo HTML fallback.
4. **LinkedIn (`linkedin_fallback`)**: Extracts public snippet contacts and profile links.
5. **Instagram (`instagram_fallback`)**: Extracts public snippet contacts and profile links.

## Setup & Running Locally (Windows `cmd`)

```cmd
cd C:\Users\Njagi\sdr-agent
set SDR_API_KEY=change-me-in-production
rem Optional search API keys:
rem set SERPER_API_KEY=your_serper_api_key
rem set GOOGLE_API_KEY=your_google_api_key
rem set GOOGLE_CSE_ID=your_custom_search_engine_id

python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
