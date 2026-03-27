//+------------------------------------------------------------------+
//|                                            XAUUSD_Predictor.mq5  |
//|                          XAUUSD ML Prediction System - EA        |
//|                          Display-Only: NO TRADING                 |
//+------------------------------------------------------------------+
#property copyright   "XAUUSD ML System"
#property version     "1.00"
#property description "Sends 1m OHLCV to Python ML server, displays prediction on chart."
#property description "NO automated trading - display and alerts only."
#property strict

#include <../Include/HttpClient.mqh>
#include <../Include/JsonParser.mqh>

//--- Input parameters
input string   ServerURL           = "http://localhost:8000";  // ML Server URL
input double   ConfidenceThreshold = 75.0;                     // Min confidence to highlight
input bool     EnableAlerts        = true;                     // Enable popup alerts
input int      BarsToSend          = 600;                      // Number of 1m bars to send
input int      DisplayX            = 20;                       // Panel X position
input int      DisplayY            = 30;                       // Panel Y position
input color    BullishColor        = clrLime;                  // Bullish text color
input color    BearishColor        = clrRed;                   // Bearish text color
input color    RangeColor          = clrYellow;                // Range text color
input color    NeutralColor        = clrGray;                  // No signal color
input color    PanelBgColor        = clrBlack;                 // Panel background
input int      FontSize            = 10;                       // Font size

//--- Global variables
datetime       g_lastCandleTime    = 0;
string         g_lastDirection     = "---";
double         g_lastConfidence    = 0.0;
double         g_lastRawProb       = 0.5;
bool           g_lastSignalActive  = false;
string         g_lastKillZone      = "NONE";
bool           g_lastMtfAligned    = false;
string         g_lastCandleTimeStr = "";
string         g_lastServerTime    = "";
bool           g_serverConnected   = false;

//--- Object name prefixes
string         OBJ_PREFIX          = "XAUML_";

//+------------------------------------------------------------------+
//| Expert initialization                                             |
//+------------------------------------------------------------------+
int OnInit()
{
   // Set timer for checking new candles
   EventSetTimer(5);  // Check every 5 seconds
   
   // Create display panel
   CreateDisplayPanel();
   UpdateDisplay();
   
   Print("XAUUSD Predictor EA initialized.");
   Print("Server URL: ", ServerURL);
   Print("Bars to send: ", BarsToSend);
   Print("Confidence threshold: ", DoubleToString(ConfidenceThreshold, 1), "%");
   
   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization                                           |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   EventKillTimer();
   DeleteDisplayObjects();
   Print("XAUUSD Predictor EA removed.");
}

//+------------------------------------------------------------------+
//| Timer function - check for new 15m candle                        |
//+------------------------------------------------------------------+
void OnTimer()
{
   // Get current 15m candle open time
   datetime currentBar = iTime(_Symbol, PERIOD_M15, 0);
   
   if(currentBar > g_lastCandleTime && currentBar > 0)
   {
      g_lastCandleTime = currentBar;
      Print("New 15m candle detected: ", TimeToString(currentBar, TIME_DATE|TIME_MINUTES));
      RequestPrediction(currentBar);
   }
}

//+------------------------------------------------------------------+
//| On each tick (also check for new candle)                         |
//+------------------------------------------------------------------+
void OnTick()
{
   datetime currentBar = iTime(_Symbol, PERIOD_M15, 0);
   
   if(currentBar > g_lastCandleTime && currentBar > 0)
   {
      g_lastCandleTime = currentBar;
      Print("New 15m candle detected (tick): ", TimeToString(currentBar, TIME_DATE|TIME_MINUTES));
      RequestPrediction(currentBar);
   }
}

//+------------------------------------------------------------------+
//| Request prediction from ML server                                |
//+------------------------------------------------------------------+
void RequestPrediction(datetime candleTime)
{
   // Collect 1m bars
   string jsonPayload = BuildRequestJSON(candleTime);
   
   if(jsonPayload == "")
   {
      Print("ERROR: Failed to build request JSON.");
      g_serverConnected = false;
      UpdateDisplay();
      return;
   }
   
   // Send HTTP POST
   string url = ServerURL + "/predict";
   string response = "";
   int httpCode = HttpPost(url, jsonPayload, response);
   
   if(httpCode == 200 && response != "")
   {
      g_serverConnected = true;
      ParseResponse(response);
      UpdateDisplay();
      
      // Alert if signal active and alerts enabled
      if(EnableAlerts && g_lastSignalActive && g_lastConfidence >= ConfidenceThreshold)
      {
         string alertMsg = StringFormat(
            "XAUUSD Signal: %s (%.1f%%) | KZ: %s | MTF: %s",
            g_lastDirection, g_lastConfidence,
            g_lastKillZone,
            g_lastMtfAligned ? "Aligned" : "Not Aligned"
         );
         Alert(alertMsg);
      }
   }
   else
   {
      g_serverConnected = false;
      Print("ERROR: Server request failed. HTTP code: ", httpCode);
      if(response != "") Print("Response: ", response);
      UpdateDisplay();
   }
}

//+------------------------------------------------------------------+
//| Build JSON request with 1m OHLCV bars                           |
//+------------------------------------------------------------------+
string BuildRequestJSON(datetime candleTime)
{
   int totalBars = BarsToSend;
   
   // Get 1m bars from M1 chart data
   MqlRates rates[];
   int copied = CopyRates(_Symbol, PERIOD_M1, 0, totalBars, rates);
   
   if(copied < 500)
   {
      Print("WARNING: Only ", copied, " M1 bars available (need 500+).");
      if(copied < 100)
      {
         Print("ERROR: Insufficient M1 data.");
         return "";
      }
   }
   
   // Build JSON string
   string json = "{\"bars\":[";
   
   for(int i = 0; i < copied; i++)
   {
      if(i > 0) json += ",";
      
      string timestamp = TimeToString(rates[i].time, TIME_DATE|TIME_MINUTES|TIME_SECONDS);
      // Convert to ISO format: "YYYY-MM-DD HH:MM:SS"
      StringReplace(timestamp, ".", "-");
      
      json += StringFormat(
         "{\"timestamp\":\"%s\",\"open\":%.5f,\"high\":%.5f,\"low\":%.5f,\"close\":%.5f,\"tick_volume\":%.0f}",
         timestamp,
         rates[i].open,
         rates[i].high,
         rates[i].low,
         rates[i].close,
         (double)rates[i].tick_volume
      );
   }
   
   // Add current_time
   string ctStr = TimeToString(candleTime, TIME_DATE|TIME_MINUTES|TIME_SECONDS);
   StringReplace(ctStr, ".", "-");
   
   json += "],\"current_time\":\"" + ctStr + "\"}";
   
   return json;
}

//+------------------------------------------------------------------+
//| Parse JSON response from server                                  |
//+------------------------------------------------------------------+
void ParseResponse(string &response)
{
   g_lastDirection     = JsonGetString(response, "direction");
   g_lastConfidence    = JsonGetDouble(response, "confidence");
   g_lastRawProb       = JsonGetDouble(response, "raw_prob");
   g_lastSignalActive  = JsonGetBool(response, "signal_active");
   g_lastKillZone      = JsonGetString(response, "kill_zone");
   g_lastMtfAligned    = JsonGetBool(response, "mtf_aligned");
   g_lastCandleTimeStr = JsonGetString(response, "candle_time");
   g_lastServerTime    = JsonGetString(response, "server_time");
   
   Print(StringFormat(
      "Prediction: %s | Conf: %.1f%% | Active: %s | KZ: %s | MTF: %s",
      g_lastDirection, g_lastConfidence,
      g_lastSignalActive ? "YES" : "NO",
      g_lastKillZone,
      g_lastMtfAligned ? "YES" : "NO"
   ));
}

//+------------------------------------------------------------------+
//| Create display panel objects                                      |
//+------------------------------------------------------------------+
void CreateDisplayPanel()
{
   DeleteDisplayObjects();
   
   // Background rectangle
   string bgName = OBJ_PREFIX + "BG";
   ObjectCreate(0, bgName, OBJ_RECTANGLE_LABEL, 0, 0, 0);
   ObjectSetInteger(0, bgName, OBJPROP_XDISTANCE, DisplayX - 5);
   ObjectSetInteger(0, bgName, OBJPROP_YDISTANCE, DisplayY - 5);
   ObjectSetInteger(0, bgName, OBJPROP_XSIZE, 280);
   ObjectSetInteger(0, bgName, OBJPROP_YSIZE, 200);
   ObjectSetInteger(0, bgName, OBJPROP_BGCOLOR, PanelBgColor);
   ObjectSetInteger(0, bgName, OBJPROP_BORDER_TYPE, BORDER_FLAT);
   ObjectSetInteger(0, bgName, OBJPROP_BORDER_COLOR, clrDarkGray);
   ObjectSetInteger(0, bgName, OBJPROP_CORNER, CORNER_LEFT_UPPER);
   ObjectSetInteger(0, bgName, OBJPROP_BACK, false);
}

//+------------------------------------------------------------------+
//| Update display with latest prediction                            |
//+------------------------------------------------------------------+
void UpdateDisplay()
{
   int y = DisplayY;
   int lineHeight = FontSize + 8;
   
   // Title
   CreateLabel("Title", "XAUUSD ML Predictor", DisplayX, y, clrWhite, FontSize + 2, true);
   y += lineHeight + 4;
   
   // Connection status
   string connStatus = g_serverConnected ? "● Connected" : "○ Disconnected";
   color connColor = g_serverConnected ? clrLime : clrRed;
   CreateLabel("Conn", connStatus, DisplayX, y, connColor, FontSize - 1, false);
   y += lineHeight;
   
   // Separator
   CreateLabel("Sep1", "─────────────────────────", DisplayX, y, clrDarkGray, FontSize - 2, false);
   y += lineHeight - 2;
   
   // Candle Time
   string ctDisplay = (g_lastCandleTimeStr != "") ? g_lastCandleTimeStr : "---";
   CreateLabel("CT", "Candle: " + ctDisplay, DisplayX, y, clrWhite, FontSize, false);
   y += lineHeight;
   
   // Direction with arrow and color
   string dirDisplay;
   color dirColor;
   if(g_lastDirection == "BULLISH")
   {
      dirDisplay = "▲ BULLISH";
      dirColor = BullishColor;
   }
   else if(g_lastDirection == "BEARISH")
   {
      dirDisplay = "▼ BEARISH";
      dirColor = BearishColor;
   }
   else if(g_lastDirection == "RANGE")
   {
      dirDisplay = "◆ RANGE";
      dirColor = RangeColor;
   }
   else
   {
      dirDisplay = "— NO SIGNAL";
      dirColor = NeutralColor;
   }
   CreateLabel("Dir", dirDisplay, DisplayX, y, dirColor, FontSize + 2, true);
   y += lineHeight + 4;
   
   // Confidence
   string confStr = StringFormat("Confidence: %.1f%%", g_lastConfidence);
   color confColor = (g_lastConfidence >= ConfidenceThreshold) ? clrYellow : clrWhite;
   CreateLabel("Conf", confStr, DisplayX, y, confColor, FontSize, false);
   y += lineHeight;
   
   // Kill Zone
   CreateLabel("KZ", "Kill Zone: " + g_lastKillZone, DisplayX, y, clrCyan, FontSize, false);
   y += lineHeight;
   
   // MTF Aligned
   string mtfStr = g_lastMtfAligned ? "✓ MTF Aligned" : "✗ MTF Not Aligned";
   color mtfColor = g_lastMtfAligned ? clrLime : clrOrange;
   CreateLabel("MTF", mtfStr, DisplayX, y, mtfColor, FontSize, false);
   y += lineHeight;
   
   // Signal Active highlight
   if(g_lastSignalActive && g_lastConfidence >= ConfidenceThreshold)
   {
      CreateLabel("Signal", "★ SIGNAL ACTIVE ★", DisplayX, y, clrYellow, FontSize + 1, true);
   }
   else
   {
      CreateLabel("Signal", "No active signal", DisplayX, y, clrDarkGray, FontSize, false);
   }
   
   ChartRedraw();
}

//+------------------------------------------------------------------+
//| Helper: Create/update a text label on chart                      |
//+------------------------------------------------------------------+
void CreateLabel(string id, string text, int x, int y, color clr, int size, bool bold)
{
   string name = OBJ_PREFIX + id;
   
   if(ObjectFind(0, name) < 0)
   {
      ObjectCreate(0, name, OBJ_LABEL, 0, 0, 0);
   }
   
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, x);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y);
   ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
   ObjectSetString(0, name, OBJPROP_FONT, bold ? "Arial Bold" : "Arial");
   ObjectSetInteger(0, name, OBJPROP_FONTSIZE, size);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
}

//+------------------------------------------------------------------+
//| Delete all display objects                                        |
//+------------------------------------------------------------------+
void DeleteDisplayObjects()
{
   int total = ObjectsTotal(0, 0, -1);
   for(int i = total - 1; i >= 0; i--)
   {
      string name = ObjectName(0, i, 0, -1);
      if(StringFind(name, OBJ_PREFIX) == 0)
      {
         ObjectDelete(0, name);
      }
   }
}
//+------------------------------------------------------------------+