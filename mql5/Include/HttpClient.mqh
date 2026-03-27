//+------------------------------------------------------------------+
//|                                               HttpClient.mqh      |
//|                          HTTP POST helper using WebRequest        |
//+------------------------------------------------------------------+
#property copyright "XAUUSD ML System"
#property version   "1.00"

//+------------------------------------------------------------------+
//| HTTP POST using MQL5 WebRequest                                   |
//| Returns HTTP status code, response body in 'response' parameter  |
//+------------------------------------------------------------------+
int HttpPost(string url, string jsonBody, string &response)
{
   char   postData[];
   char   result[];
   string headers = "Content-Type: application/json\r\n";
   string resultHeaders;
   int    timeout = 10000;  // 10 seconds
   
   // Convert JSON string to char array
   StringToCharArray(jsonBody, postData, 0, WHOLE_ARRAY, CP_UTF8);
   
   // Remove null terminator from array for proper Content-Length
   int dataSize = ArraySize(postData);
   if(dataSize > 0 && postData[dataSize - 1] == 0)
      dataSize--;
   ArrayResize(postData, dataSize);
   
   // Reset result
   ArrayResize(result, 0);
   response = "";
   
   // Make the request
   int httpCode = WebRequest(
      "POST",          // method
      url,             // URL
      headers,         // headers
      timeout,         // timeout
      postData,        // POST data
      result,          // server response body
      resultHeaders    // server response headers
   );
   
   if(httpCode == -1)
   {
      int error = GetLastError();
      Print("HTTP ERROR: WebRequest failed. Error code: ", error);
      
      if(error == 4060)
      {
         Print("ERROR 4060: URL not allowed. Add '", url, "' to:");
         Print("  Tools -> Options -> Expert Advisors -> Allow WebRequest for listed URL");
      }
      else if(error == 4014)
      {
         Print("ERROR 4014: WebRequest not allowed. Enable in Expert Advisors settings.");
      }
      
      return -1;
   }
   
   // Convert response to string
   if(ArraySize(result) > 0)
   {
      response = CharArrayToString(result, 0, WHOLE_ARRAY, CP_UTF8);
   }
   
   return httpCode;
}

//+------------------------------------------------------------------+
//| HTTP GET using MQL5 WebRequest                                    |
//+------------------------------------------------------------------+
int HttpGet(string url, string &response)
{
   char   postData[];
   char   result[];
   string headers = "";
   string resultHeaders;
   int    timeout = 5000;  // 5 seconds
   
   ArrayResize(postData, 0);
   ArrayResize(result, 0);
   response = "";
   
   int httpCode = WebRequest(
      "GET",
      url,
      headers,
      timeout,
      postData,
      result,
      resultHeaders
   );
   
   if(httpCode == -1)
   {
      Print("HTTP GET ERROR: ", GetLastError());
      return -1;
   }
   
   if(ArraySize(result) > 0)
   {
      response = CharArrayToString(result, 0, WHOLE_ARRAY, CP_UTF8);
   }
   
   return httpCode;
}
//+------------------------------------------------------------------+
