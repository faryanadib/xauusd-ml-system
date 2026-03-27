//+------------------------------------------------------------------+
//|                                              JsonParser.mqh       |
//|                          Simple JSON response parser              |
//+------------------------------------------------------------------+
#property copyright "XAUUSD ML System"
#property version   "1.00"

//+------------------------------------------------------------------+
//| Extract a string value from JSON by key                          |
//| Handles: "key": "value" and "key": value                        |
//+------------------------------------------------------------------+
string JsonGetString(string &json, string key)
{
   string searchKey = "\"" + key + "\"";
   int keyPos = StringFind(json, searchKey);
   
   if(keyPos < 0)
      return "";
   
   // Find the colon after the key
   int colonPos = StringFind(json, ":", keyPos + StringLen(searchKey));
   if(colonPos < 0)
      return "";
   
   // Skip whitespace after colon
   int startPos = colonPos + 1;
   while(startPos < StringLen(json) && StringGetCharacter(json, startPos) == ' ')
      startPos++;
   
   if(startPos >= StringLen(json))
      return "";
   
   // Check if value is quoted string
   if(StringGetCharacter(json, startPos) == '"')
   {
      startPos++;  // skip opening quote
      int endPos = StringFind(json, "\"", startPos);
      if(endPos < 0)
         return "";
      return StringSubstr(json, startPos, endPos - startPos);
   }
   
   // Unquoted value (number, bool, null) - read until , or }
   int endPos = startPos;
   while(endPos < StringLen(json))
   {
      ushort ch = StringGetCharacter(json, endPos);
      if(ch == ',' || ch == '}' || ch == ' ' || ch == '\n' || ch == '\r')
         break;
      endPos++;
   }
   
   return StringSubstr(json, startPos, endPos - startPos);
}

//+------------------------------------------------------------------+
//| Extract a double value from JSON by key                          |
//+------------------------------------------------------------------+
double JsonGetDouble(string &json, string key)
{
   string val = JsonGetString(json, key);
   if(val == "" || val == "null")
      return 0.0;
   return StringToDouble(val);
}

//+------------------------------------------------------------------+
//| Extract an integer value from JSON by key                        |
//+------------------------------------------------------------------+
int JsonGetInt(string &json, string key)
{
   string val = JsonGetString(json, key);
   if(val == "" || val == "null")
      return 0;
   return (int)StringToInteger(val);
}

//+------------------------------------------------------------------+
//| Extract a boolean value from JSON by key                         |
//+------------------------------------------------------------------+
bool JsonGetBool(string &json, string key)
{
   string val = JsonGetString(json, key);
   if(val == "true")
      return true;
   return false;
}
//+------------------------------------------------------------------+
