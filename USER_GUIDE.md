# Sales Intelligence Chatbot — User Guide

Ask questions about company sales data in plain English. No Excel, no SQL, no formulas.

---

## What It Does

The chatbot connects to the company sales database and answers your questions instantly. You type a question the same way you would ask a colleague, and it replies with the number, breakdown, or chart you need.

Numbers come directly from the database — the AI does not guess or estimate.

---

## How to Open It

1. **Open your browser** and go to: **http://localhost:8501**  
   *(The address will be given to you by whoever set up the chatbot on your machine or your team's shared server.)*

2. **Type your question** in the box at the bottom of the page and press **Enter**.

3. **Read the answer.** If a chart appears, it shows the trend or forecast visually.

4. Click **Show details** under any answer to see the exact database query that was run and the raw data table behind the answer.

---

## 12 Example Questions

Copy and paste any of these, or use them as inspiration for your own.

| # | Question | What you get |
|---|----------|-------------|
| 1 | What is the total sales? | Single grand total across all data |
| 2 | What is the total sales for 2025? | Total filtered to fiscal year 2025 |
| 3 | What is the total sales for Q1 2025? | Total filtered to one quarter |
| 4 | Sales by region, highest first | Table of regions ranked by total sales |
| 5 | Top 5 brands by gross margin | Ranked list of the top 5 brands |
| 6 | What is the gross margin % by SBU? | Derived percentage per business unit |
| 7 | Show total sales by customer segment | Cloud, Corporate, Retail, SMB, Others |
| 8 | Show me the quarterly sales trend | Line chart across all years by quarter |
| 9 | Show the monthly gross margin for 2024 | Month-by-month table for a specific year |
| 10 | Forecast next quarter's revenue | Linear-trend projection with confidence |
| 11 | Which brand has the highest total sales? | Top-ranked brand with its value |
| 12 | Show budget achievement % by region | Sales ÷ budget × 100, per region |

---

## Follow-Up Questions

You can ask a follow-up question after any answer without repeating yourself:

> **You:** Total sales for 2025  
> **Bot:** The total Sales is $1,066,956,218.68.
>
> **You:** What about 2024?  
> **Bot:** *(gives 2024 total automatically)*
>
> **You:** Break it down by region  
> **Bot:** *(gives 2024 sales broken down by region)*

Phrases that trigger a follow-up: *"what about"*, *"same for"*, *"break it down by"*, *"and the margin?"*, *"by region"*, *"that for 2023"*.

Click **Clear chat** in the left sidebar to start a fresh conversation.

---

## What It Can Answer

- **Totals and averages** for any measure: Sales, COGS, Gross Margin, Budget, Inventory, Billed Quantity, Invoice Count
- **Filtered totals** by year, quarter, month, region, country, city, brand, SBU, business unit, customer segment, product category, material type, GTM, and more
- **Rankings and top-N** — top 5 brands, highest city, lowest margin SBU
- **Derived metrics** — gross margin %, budget achievement %, average selling price (ASP)
- **Time-series trends** with a line chart — monthly, quarterly, or annual
- **Forecasts** — linear-trend projection for the next 3 periods

---

## What It Cannot Answer

| You ask | What happens |
|---------|-------------|
| A question about geography, news, or anything unrelated to sales | Friendly message explaining it only covers sales data |
| A question about a year or filter with no data (e.g., 1990) | Honest "no data found" message |
| A question it could not understand | It asks you to rephrase with more specific terms |

The chatbot will **never** make up a number. If it cannot find the data, it says so.

---

## Tips for Best Results

- **Name the measure explicitly** when you can: *"total SALES"* is clearer than *"total numbers"*.
- **Name the year or quarter** if you want a specific period: *"sales for 2024"*, *"Q2 2025"*.
- **Use dimension names** the system knows: Region, Country, City, Brand, SBU, Business Unit, Customer Segment, Product Category, Material Type, GTM.
- If you get an unexpected answer, click **Show details** to see the SQL query — it tells you exactly what was filtered and grouped.
- If something looks wrong, try rephrasing: *"total sales for fiscal year 2024 in Riyadh, broken down by brand"* is always more reliable than an ambiguous short phrase.

---

## Getting Help

If the chatbot cannot answer or gives an error message, contact the person who set it up. They can check the `chatbot.log` file which records every question and the SQL that was run.
