# MQL5 Expert Advisor - Installation Guide

## Overview

The XAUUSD Predictor EA displays ML predictions on your MetaTrader 5 chart.
It does **NOT** execute any trades - display and alerts only.

## Prerequisites

- MetaTrader 5 (desktop version)
- Python ML server running on localhost:8000
- XAUUSD M15 chart open

## Installation Steps

### Step 1: Locate Your MT5 Data Folder

1. Open MetaTrader 5
2. Go to **File → Open Data Folder**
3. This opens your MT5 data directory (e.g., `C:\Users\You\AppData\Roaming\MetaQuotes\Terminal\ABC123\`)

### Step 2: Copy Files

Copy the MQL5 files to the correct locations:

```
MT5 Data Folder/
└── MQL5/
    ├── Experts/
    │   └── XAUUSD_Predictor.mq5     ← Copy here
    └── Include/
        ├── HttpClient.mqh            ← Copy here
        └── JsonParser.mqh            ← Copy here
```

### Step 3: Allow WebRequest

**This is critical!** MT5 blocks HTTP requests by default.

1. In MT5, go to **Tools → Options → Expert Advisors**
2. Check ✅ **Allow WebRequest for listed URL**
3. Click **Add** and enter: `http://localhost:8000`
4. Click **OK**

### Step 4: Compile the EA

1. In MT5, press **F4** (or go to **Tools → MetaQuotes Language Editor**)
2. Open `Experts/XAUUSD_Predictor.mq5`
3. Press **F7** to compile
4. Verify: **0 errors** in the log

### Step 5: Attach to Chart

1. Open a **XAUUSD M15** chart
2. In the **Navigator** panel (Ctrl+N), expand **Expert Advisors**
3. Drag **XAUUSD_Predictor** onto the chart
4. In the popup dialog:
   - **Common** tab: Check ✅ "Allow Algo Trading"
   - **Inputs** tab: Configure settings (see below)
5. Click **OK**

### Step 6: Verify Connection

Look at the panel on the chart:
- **● Connected** (green) = working
- **○ Disconnected** (red) = check server

Also check the **Experts** tab (Ctrl+T → Experts) for log messages.

## EA Input Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| ServerURL | http://localhost:8000 | ML server address |
| ConfidenceThreshold | 75.0 | Min confidence % to highlight signal |
| EnableAlerts | true | Show popup alerts for signals |
| BarsToSend | 600 | Number of 1m bars to send (min 500) |
| DisplayX | 20 | Panel X position on chart |
| DisplayY | 30 | Panel Y position on chart |
| BullishColor | Lime | Color for bullish predictions |
| BearishColor | Red | Color for bearish predictions |
| NeutralColor | Gray | Color for no-signal |
| FontSize | 10 | Display font size |

## Chart Display

The EA shows a panel with:

```
┌─────────────────────────┐
│  XAUUSD ML Predictor    │
│  ● Connected            │
│  ─────────────────────  │
│  Candle: 2024-01-15T10:00│
│  ▲ BULLISH              │
│  Confidence: 78.5%      │
│  Kill Zone: London      │
│  ✓ MTF Aligned          │
│  ★ SIGNAL ACTIVE ★      │
└─────────────────────────┘
```

## Troubleshooting

### "URL not allowed" Error
→ Add `http://localhost:8000` to Tools → Options → Expert Advisors → Allow WebRequest

### "Disconnected" Status
→ Make sure the Python server is running: `python server.py`

### No Data / Empty Predictions
→ Ensure enough M1 history is loaded. Right-click chart → select "Show All" in the timeframe selector.

### Compilation Errors
→ Ensure HttpClient.mqh and JsonParser.mqh are in the `Include` folder.
→ Check that the include paths match: `#include <../Include/HttpClient.mqh>`

### EA Not Running
→ Check that **Algo Trading** button is enabled (green icon in toolbar).
→ Check Expert Advisors settings in Tools → Options.

## How It Works

1. EA detects a new 15-minute candle open
2. Collects the last 600 one-minute OHLCV bars
3. Sends them as JSON to the Python server via HTTP POST
4. Server calculates all features and runs ML prediction
5. EA receives response and updates the chart display
6. If signal is active and above threshold, triggers an alert

## Important Notes

- **NO TRADING**: This EA only displays information
- Server must be running before attaching the EA
- Each prediction sends ~600 bars (~50KB payload)
- Predictions happen once per 15-minute candle (not on every tick)
- All timestamps are in UTC
