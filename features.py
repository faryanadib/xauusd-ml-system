"""
Comprehensive Feature Extraction System for Forex Trading
==========================================================
Author: DeepAgent
Date: 2026-03-15

This module implements a feature extraction system with strict no-leakage rules.
All features are calculated using ONLY closed candles BEFORE current_time.

Main Function: extract_features(df_1m: pd.DataFrame, current_time: pd.Timestamp) -> dict

20 Feature Groups implemented:
- GROUP 1-3: Session/Day levels, Liquidity sweeps
- GROUP 4-6: Swing structure, BoS/CHoCH, Trend lines
- GROUP 7-9: FVG, 1m/5m microstructure
- GROUP 10-13: Multi-timeframe candle features
- GROUP 14-15: MTF alignment, Chart patterns
- GROUP 16-18: EMA, RSI, Volatility
- GROUP 19-20: Kill zones, Session/Calendar
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, List
from functools import lru_cache
import warnings
warnings.filterwarnings('ignore')

# Try to import pandas_ta, fallback to manual implementations if not available
try:
    import pandas_ta as ta
    HAS_PANDAS_TA = True
except ImportError:
    HAS_PANDAS_TA = False

# =============================================================================
# CONSTANTS
# =============================================================================

# Session times in UTC
ASIA_START, ASIA_END = 2, 5      # 02:00-05:00 UTC
LONDON_START, LONDON_END = 7, 10  # 07:00-10:00 UTC
NY_START, NY_END = 13, 16         # 13:00-16:00 UTC
LONDON_CLOSE_START, LONDON_CLOSE_END = 15, 17  # 15:00-17:00 UTC

# Kill Zone times (same as session times for this implementation)
KILL_ZONES = {
    'asian': (2, 5),
    'london': (7, 10),
    'ny': (13, 16),
    'london_close': (15, 17)
}

# Swing detection parameters
PIVOT_LOOKBACK = 2  # 5-candle pivot: 2 candles on each side

# Pattern detection lookback
PATTERN_LOOKBACK = 100  # 100 15m candles

# =============================================================================
# HELPER FUNCTIONS - Indicators (fallback if pandas-ta not available)
# =============================================================================

def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate EMA using pandas ewm."""
    return series.ewm(span=period, adjust=False).mean()

def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI manually."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = (-delta).where(delta < 0, 0)
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate ATR."""
    high = df['high']
    low = df['low']
    close = df['close']
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()

def calculate_bollinger_bands(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate Bollinger Bands."""
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = sma + (std_dev * std)
    lower = sma - (std_dev * std)
    return upper, sma, lower

def calculate_garman_klass(df: pd.DataFrame, period: int = 20) -> float:
    """Calculate Garman-Klass volatility estimator."""
    if len(df) < period:
        return np.nan
    df_period = df.iloc[-period:]
    log_hl = np.log(df_period['high'] / df_period['low']) ** 2
    log_co = np.log(df_period['close'] / df_period['open']) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    return np.sqrt(gk.mean() * 252)  # Annualized

# =============================================================================
# HELPER FUNCTIONS - Data Resampling
# =============================================================================

def resample_to_timeframe(df_1m: pd.DataFrame, timeframe: str, current_time: pd.Timestamp) -> pd.DataFrame:
    """
    Resample 1m data to higher timeframe, using only CLOSED candles before current_time.
    
    NO LEAKAGE: Only includes complete candles that closed BEFORE current_time.
    """
    # Filter to only data before current_time
    df_filtered = df_1m[df_1m.index < current_time].copy()
    
    if df_filtered.empty:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'tick_volume'])
    
    # Resample
    resampled = df_filtered.resample(timeframe, label='left', closed='left').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'tick_volume': 'sum'
    }).dropna()
    
    # Remove the last candle if it's not complete
    # A candle is complete if the next period start <= current_time
    if not resampled.empty:
        last_candle_time = resampled.index[-1]
        if timeframe == '5min':
            next_period = last_candle_time + pd.Timedelta(minutes=5)
        elif timeframe == '15min':
            next_period = last_candle_time + pd.Timedelta(minutes=15)
        elif timeframe == '1h':
            next_period = last_candle_time + pd.Timedelta(hours=1)
        elif timeframe == '4h':
            next_period = last_candle_time + pd.Timedelta(hours=4)
        elif timeframe == '1D':
            next_period = last_candle_time + pd.Timedelta(days=1)
        else:
            next_period = last_candle_time
        
        # If next period hasn't started, the last candle is incomplete
        if next_period > current_time:
            resampled = resampled.iloc[:-1]
    
    return resampled

def get_previous_15m_candle_1m_data(df_1m: pd.DataFrame, current_time: pd.Timestamp) -> pd.DataFrame:
    """
    Get the 1m candles that are INSIDE the PREVIOUS 15m candle.
    
    NO LEAKAGE: Only returns candles from the completed previous 15m candle.
    """
    # Current 15m candle start time
    current_15m_start = current_time.floor('15min')
    # Previous 15m candle start time
    prev_15m_start = current_15m_start - pd.Timedelta(minutes=15)
    # Previous 15m candle end time (exclusive)
    prev_15m_end = current_15m_start
    
    return df_1m[(df_1m.index >= prev_15m_start) & (df_1m.index < prev_15m_end)]

def get_previous_15m_candle_5m_data(df_1m: pd.DataFrame, current_time: pd.Timestamp) -> pd.DataFrame:
    """
    Get the 5m candles that are INSIDE the PREVIOUS 15m candle.
    
    NO LEAKAGE: Only returns 5m candles from the completed previous 15m candle.
    """
    # Get 1m data from previous 15m candle
    prev_15m_1m = get_previous_15m_candle_1m_data(df_1m, current_time)
    
    if prev_15m_1m.empty:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'tick_volume'])
    
    # Resample to 5m
    return prev_15m_1m.resample('5min', label='left', closed='left').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'tick_volume': 'sum'
    }).dropna()

# =============================================================================
# HELPER FUNCTIONS - Swing Detection
# =============================================================================

def detect_swing_highs(df: pd.DataFrame, lookback: int = PIVOT_LOOKBACK) -> pd.Series:
    """
    Detect swing highs using pivot method.
    A swing high is where High[i] > all neighboring highs within lookback.
    
    NO LEAKAGE: Uses only completed candles.
    """
    highs = df['high']
    swing_highs = pd.Series(False, index=df.index)
    
    for i in range(lookback, len(df) - lookback):
        left_range = highs.iloc[i - lookback:i]
        right_range = highs.iloc[i + 1:i + 1 + lookback]
        current = highs.iloc[i]
        
        if current > left_range.max() and current > right_range.max():
            swing_highs.iloc[i] = True
    
    return swing_highs

def detect_swing_lows(df: pd.DataFrame, lookback: int = PIVOT_LOOKBACK) -> pd.Series:
    """
    Detect swing lows using pivot method.
    A swing low is where Low[i] < all neighboring lows within lookback.
    
    NO LEAKAGE: Uses only completed candles.
    """
    lows = df['low']
    swing_lows = pd.Series(False, index=df.index)
    
    for i in range(lookback, len(df) - lookback):
        left_range = lows.iloc[i - lookback:i]
        right_range = lows.iloc[i + 1:i + 1 + lookback]
        current = lows.iloc[i]
        
        if current < left_range.min() and current < right_range.min():
            swing_lows.iloc[i] = True
    
    return swing_lows

def get_swing_points(df: pd.DataFrame, lookback: int = PIVOT_LOOKBACK) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Get swing high and low points as DataFrames with prices.
    
    Returns: (swing_highs_df, swing_lows_df) with columns ['price', 'index']
    """
    swing_high_mask = detect_swing_highs(df, lookback)
    swing_low_mask = detect_swing_lows(df, lookback)
    
    swing_highs = df[swing_high_mask][['high']].rename(columns={'high': 'price'})
    swing_lows = df[swing_low_mask][['low']].rename(columns={'low': 'price'})
    
    return swing_highs, swing_lows

# =============================================================================
# HELPER FUNCTIONS - Session Helpers
# =============================================================================

def get_session_data(df_1m: pd.DataFrame, date: pd.Timestamp, session: str, current_time: pd.Timestamp) -> pd.DataFrame:
    """
    Get 1m data for a specific session on a specific date.
    
    NO LEAKAGE: Only returns data up to current_time.
    """
    if session == 'asia':
        start_hour, end_hour = ASIA_START, ASIA_END
    elif session == 'london':
        start_hour, end_hour = LONDON_START, LONDON_END
    elif session == 'ny':
        start_hour, end_hour = NY_START, NY_END
    else:
        return pd.DataFrame()
    
    session_start = date.replace(hour=start_hour, minute=0, second=0, microsecond=0)
    session_end = date.replace(hour=end_hour, minute=0, second=0, microsecond=0)
    
    # Only include data before current_time
    end_filter = min(session_end, current_time)
    
    return df_1m[(df_1m.index >= session_start) & (df_1m.index < end_filter)]

def get_previous_day(current_time: pd.Timestamp) -> pd.Timestamp:
    """Get the previous trading day."""
    current_date = current_time.normalize()
    prev_date = current_date - pd.Timedelta(days=1)
    # Skip weekends
    while prev_date.dayofweek >= 5:  # Saturday=5, Sunday=6
        prev_date -= pd.Timedelta(days=1)
    return prev_date

# =============================================================================
# HELPER FUNCTIONS - FVG Detection
# =============================================================================

def detect_fvg(df: pd.DataFrame, lookback: int = 100) -> List[Dict]:
    """
    Detect Fair Value Gaps on closed candles.
    
    Bullish FVG: Low[i+2] > High[i] (gap up)
    Bearish FVG: High[i+2] < Low[i] (gap down)
    
    NO LEAKAGE: Uses only closed candles.
    
    Returns list of dicts with: type, start_idx, gap_top, gap_bottom, filled
    """
    if len(df) < 3:
        return []
    
    df_subset = df.iloc[-lookback:] if len(df) > lookback else df
    fvgs = []
    
    for i in range(len(df_subset) - 2):
        high_i = df_subset['high'].iloc[i]
        low_i = df_subset['low'].iloc[i]
        low_i2 = df_subset['low'].iloc[i + 2]
        high_i2 = df_subset['high'].iloc[i + 2]
        
        # Bullish FVG: gap between Low[i+2] and High[i]
        if low_i2 > high_i:
            gap_top = low_i2
            gap_bottom = high_i
            # Check if filled by subsequent candles
            filled = False
            for j in range(i + 3, len(df_subset)):
                if df_subset['low'].iloc[j] <= gap_top:
                    filled = True
                    break
            fvgs.append({
                'type': 'bullish',
                'idx': df_subset.index[i],
                'gap_top': gap_top,
                'gap_bottom': gap_bottom,
                'size': gap_top - gap_bottom,
                'filled': filled
            })
        
        # Bearish FVG: gap between High[i+2] and Low[i]
        if high_i2 < low_i:
            gap_top = low_i
            gap_bottom = high_i2
            # Check if filled by subsequent candles
            filled = False
            for j in range(i + 3, len(df_subset)):
                if df_subset['high'].iloc[j] >= gap_bottom:
                    filled = True
                    break
            fvgs.append({
                'type': 'bearish',
                'idx': df_subset.index[i],
                'gap_top': gap_top,
                'gap_bottom': gap_bottom,
                'size': gap_top - gap_bottom,
                'filled': filled
            })
    
    return fvgs

# =============================================================================
# HELPER FUNCTIONS - Trend Line Detection
# =============================================================================

def fit_trend_line(points: pd.DataFrame, min_touches: int = 3) -> Optional[Dict]:
    """
    Fit a trend line to swing points.
    
    Returns dict with: slope, intercept, touches, valid
    """
    if len(points) < min_touches:
        return None
    
    # Convert index to numeric for regression
    x = np.arange(len(points))
    y = points['price'].values
    
    # Simple linear regression
    if len(x) < 2:
        return None
    
    slope = np.polyfit(x, y, 1)[0]
    intercept = np.polyfit(x, y, 1)[1]
    
    # Calculate fitted values
    fitted = slope * x + intercept
    
    # Count touches (points close to line)
    tolerance = 0.002 * y.mean()  # 0.2% tolerance
    touches = np.sum(np.abs(y - fitted) <= tolerance)
    
    return {
        'slope': slope,
        'intercept': intercept,
        'touches': int(touches),
        'valid': touches >= min_touches,
        'last_x': x[-1],
        'last_y': fitted[-1]
    }

# =============================================================================
# HELPER FUNCTIONS - Pattern Detection
# =============================================================================

def detect_double_top(swing_highs: pd.DataFrame, tolerance_pct: float = 0.002) -> Tuple[bool, float]:
    """
    Detect double top pattern: 2 swing highs at similar levels.
    """
    if len(swing_highs) < 2:
        return False, 0.0
    
    recent_highs = swing_highs.tail(5)['price'].values
    if len(recent_highs) < 2:
        return False, 0.0
    
    for i in range(len(recent_highs) - 1):
        for j in range(i + 1, len(recent_highs)):
            diff = abs(recent_highs[i] - recent_highs[j]) / recent_highs[i]
            if diff <= tolerance_pct:
                return True, (recent_highs[i] + recent_highs[j]) / 2
    
    return False, 0.0

def detect_double_bottom(swing_lows: pd.DataFrame, tolerance_pct: float = 0.002) -> Tuple[bool, float]:
    """
    Detect double bottom pattern: 2 swing lows at similar levels.
    """
    if len(swing_lows) < 2:
        return False, 0.0
    
    recent_lows = swing_lows.tail(5)['price'].values
    if len(recent_lows) < 2:
        return False, 0.0
    
    for i in range(len(recent_lows) - 1):
        for j in range(i + 1, len(recent_lows)):
            diff = abs(recent_lows[i] - recent_lows[j]) / recent_lows[i]
            if diff <= tolerance_pct:
                return True, (recent_lows[i] + recent_lows[j]) / 2
    
    return False, 0.0

def detect_head_shoulders(swing_highs: pd.DataFrame) -> Tuple[bool, float]:
    """
    Detect head and shoulders: 3 swing highs, middle one highest.
    """
    if len(swing_highs) < 3:
        return False, 0.0
    
    recent = swing_highs.tail(5)['price'].values
    if len(recent) < 3:
        return False, 0.0
    
    # Check for pattern in last 3-5 swings
    for i in range(len(recent) - 2):
        left = recent[i]
        head = recent[i + 1]
        right = recent[i + 2] if i + 2 < len(recent) else recent[-1]
        
        # Head must be highest, shoulders roughly equal
        if head > left and head > right:
            shoulder_diff = abs(left - right) / left
            if shoulder_diff <= 0.005:  # 0.5% tolerance
                neckline = (left + right) / 2 * 0.995  # Approximate neckline
                return True, neckline
    
    return False, 0.0

def detect_inverse_head_shoulders(swing_lows: pd.DataFrame) -> Tuple[bool, float]:
    """
    Detect inverse head and shoulders: 3 swing lows, middle one lowest.
    """
    if len(swing_lows) < 3:
        return False, 0.0
    
    recent = swing_lows.tail(5)['price'].values
    if len(recent) < 3:
        return False, 0.0
    
    for i in range(len(recent) - 2):
        left = recent[i]
        head = recent[i + 1]
        right = recent[i + 2] if i + 2 < len(recent) else recent[-1]
        
        if head < left and head < right:
            shoulder_diff = abs(left - right) / left
            if shoulder_diff <= 0.005:
                neckline = (left + right) / 2 * 1.005
                return True, neckline
    
    return False, 0.0

def detect_ascending_triangle(swing_highs: pd.DataFrame, swing_lows: pd.DataFrame, tolerance_pct: float = 0.002) -> bool:
    """
    Ascending triangle: flat resistance (similar highs), rising support (higher lows).
    """
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return False
    
    recent_highs = swing_highs.tail(4)['price'].values
    recent_lows = swing_lows.tail(4)['price'].values
    
    # Check flat resistance
    if len(recent_highs) >= 2:
        high_diff = np.std(recent_highs) / np.mean(recent_highs)
        flat_resistance = high_diff <= tolerance_pct
    else:
        flat_resistance = False
    
    # Check rising support
    rising_support = len(recent_lows) >= 2 and all(recent_lows[i] <= recent_lows[i+1] for i in range(len(recent_lows)-1))
    
    return flat_resistance and rising_support

def detect_descending_triangle(swing_highs: pd.DataFrame, swing_lows: pd.DataFrame, tolerance_pct: float = 0.002) -> bool:
    """
    Descending triangle: falling resistance (lower highs), flat support (similar lows).
    """
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return False
    
    recent_highs = swing_highs.tail(4)['price'].values
    recent_lows = swing_lows.tail(4)['price'].values
    
    # Check falling resistance
    falling_resistance = len(recent_highs) >= 2 and all(recent_highs[i] >= recent_highs[i+1] for i in range(len(recent_highs)-1))
    
    # Check flat support
    if len(recent_lows) >= 2:
        low_diff = np.std(recent_lows) / np.mean(recent_lows)
        flat_support = low_diff <= tolerance_pct
    else:
        flat_support = False
    
    return falling_resistance and flat_support

# =============================================================================
# HELPER FUNCTIONS - Candle Pattern Detection
# =============================================================================

def is_pin_bar(candle: pd.Series, multiplier: float = 2.0) -> bool:
    """Pin bar: long wick, small body."""
    body = abs(candle['close'] - candle['open'])
    total_range = candle['high'] - candle['low']
    if total_range == 0:
        return False
    
    upper_wick = candle['high'] - max(candle['open'], candle['close'])
    lower_wick = min(candle['open'], candle['close']) - candle['low']
    
    return max(upper_wick, lower_wick) >= multiplier * body

def is_engulfing(current: pd.Series, previous: pd.Series) -> int:
    """
    Engulfing pattern.
    Returns: 1 (bullish), -1 (bearish), 0 (none)
    """
    curr_body = current['close'] - current['open']
    prev_body = previous['close'] - previous['open']
    
    # Bullish engulfing
    if prev_body < 0 and curr_body > 0:
        if current['close'] > previous['open'] and current['open'] < previous['close']:
            return 1
    
    # Bearish engulfing
    if prev_body > 0 and curr_body < 0:
        if current['close'] < previous['open'] and current['open'] > previous['close']:
            return -1
    
    return 0

def is_inside_bar(current: pd.Series, previous: pd.Series) -> bool:
    """Inside bar: current range is within previous range."""
    return current['high'] <= previous['high'] and current['low'] >= previous['low']

def is_marubozu(candle: pd.Series, threshold: float = 0.1) -> bool:
    """Marubozu: very small wicks relative to body."""
    body = abs(candle['close'] - candle['open'])
    total_range = candle['high'] - candle['low']
    if total_range == 0:
        return False
    
    upper_wick = candle['high'] - max(candle['open'], candle['close'])
    lower_wick = min(candle['open'], candle['close']) - candle['low']
    
    return (upper_wick + lower_wick) <= threshold * total_range

def is_doji(candle: pd.Series, threshold: float = 0.1) -> bool:
    """Doji: very small body relative to range."""
    body = abs(candle['close'] - candle['open'])
    total_range = candle['high'] - candle['low']
    if total_range == 0:
        return True  # No movement is a doji
    return body <= threshold * total_range

# =============================================================================
# HELPER FUNCTIONS - Normalization
# =============================================================================

def normalize_to_pips(value: float, close: float) -> float:
    """Normalize value to pips: (value / close) * 10000"""
    if close == 0 or pd.isna(close):
        return np.nan
    return (value / close) * 10000

def normalize_to_ntr(value: float, ntr: float, close: float) -> float:
    """Normalize value to NTR: value / (ntr * close)"""
    if ntr == 0 or close == 0 or pd.isna(ntr) or pd.isna(close):
        return np.nan
    return value / (ntr * close)

# =============================================================================
# FEATURE EXTRACTION - GROUP 1: Session High/Low
# =============================================================================

def extract_session_features(df_1m: pd.DataFrame, current_time: pd.Timestamp, ref_price: float, close_prev: float) -> Dict:
    """
    GROUP 1: Session High/Low (Current & Previous)
    
    NO LEAKAGE: Uses only closed candles before current_time.
    """
    features = {}
    
    current_date = current_time.normalize()
    prev_date = get_previous_day(current_time)
    
    sessions = ['asia', 'london', 'ny']
    session_names = ['Asia', 'London', 'NY']
    
    for session, name in zip(sessions, session_names):
        # Current day session (only data before current_time)
        current_session = get_session_data(df_1m, current_date, session, current_time)
        if not current_session.empty:
            session_high = current_session['high'].max()
            session_low = current_session['low'].min()
        else:
            session_high = np.nan
            session_low = np.nan
        
        features[f'{name}_High'] = session_high
        features[f'{name}_Low'] = session_low
        
        # Distance from session levels
        if not pd.isna(session_high):
            features[f'{name}_High_dist'] = normalize_to_pips(ref_price - session_high, close_prev)
            features[f'Is_{name}_High_Broken'] = 1 if ref_price > session_high else 0
        else:
            features[f'{name}_High_dist'] = np.nan
            features[f'Is_{name}_High_Broken'] = 0
        
        if not pd.isna(session_low):
            features[f'{name}_Low_dist'] = normalize_to_pips(ref_price - session_low, close_prev)
            features[f'Is_{name}_Low_Broken'] = 1 if ref_price < session_low else 0
        else:
            features[f'{name}_Low_dist'] = np.nan
            features[f'Is_{name}_Low_Broken'] = 0
        
        # Previous day session
        prev_session = get_session_data(df_1m, prev_date, session, prev_date + pd.Timedelta(days=1))
        if not prev_session.empty:
            prev_high = prev_session['high'].max()
            prev_low = prev_session['low'].min()
        else:
            prev_high = np.nan
            prev_low = np.nan
        
        features[f'Prev_{name}_High'] = prev_high
        features[f'Prev_{name}_Low'] = prev_low
        
        # Distance from previous session levels
        if not pd.isna(prev_high):
            features[f'Prev_{name}_High_dist'] = normalize_to_pips(ref_price - prev_high, close_prev)
            features[f'Is_Prev_{name}_High_Broken'] = 1 if ref_price > prev_high else 0
        else:
            features[f'Prev_{name}_High_dist'] = np.nan
            features[f'Is_Prev_{name}_High_Broken'] = 0
        
        if not pd.isna(prev_low):
            features[f'Prev_{name}_Low_dist'] = normalize_to_pips(ref_price - prev_low, close_prev)
            features[f'Is_Prev_{name}_Low_Broken'] = 1 if ref_price < prev_low else 0
        else:
            features[f'Prev_{name}_Low_dist'] = np.nan
            features[f'Is_Prev_{name}_Low_Broken'] = 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 2: Previous Day Levels (PDH/PDL/PDC)
# =============================================================================

def extract_previous_day_features(df_1m: pd.DataFrame, current_time: pd.Timestamp, ref_price: float, close_prev: float, ntr_daily: float) -> Dict:
    """
    GROUP 2: Previous Day Levels (PDH/PDL/PDC)
    
    NO LEAKAGE: Uses only completed daily candles.
    """
    features = {}
    
    current_date = current_time.normalize()
    
    for i in range(1, 4):
        # Get data for day i days ago
        target_date = current_date - pd.Timedelta(days=i)
        # Skip weekends
        while target_date.dayofweek >= 5:
            target_date -= pd.Timedelta(days=1)
        
        day_start = target_date
        day_end = target_date + pd.Timedelta(days=1)
        
        day_data = df_1m[(df_1m.index >= day_start) & (df_1m.index < day_end)]
        
        if not day_data.empty:
            pdh = day_data['high'].max()
            pdl = day_data['low'].min()
            pdc = day_data['close'].iloc[-1]
        else:
            pdh = np.nan
            pdl = np.nan
            pdc = np.nan
        
        features[f'PDH{i}'] = pdh
        features[f'PDL{i}'] = pdl
        features[f'PDC{i}'] = pdc
        
        # Distance normalized to daily NTR
        if not pd.isna(pdh) and ntr_daily > 0:
            features[f'PDH{i}_dist'] = normalize_to_ntr(ref_price - pdh, ntr_daily, close_prev)
            features[f'Is_PDH{i}_Broken'] = 1 if ref_price > pdh else 0
        else:
            features[f'PDH{i}_dist'] = np.nan
            features[f'Is_PDH{i}_Broken'] = 0
        
        if not pd.isna(pdl) and ntr_daily > 0:
            features[f'PDL{i}_dist'] = normalize_to_ntr(ref_price - pdl, ntr_daily, close_prev)
            features[f'Is_PDL{i}_Broken'] = 1 if ref_price < pdl else 0
        else:
            features[f'PDL{i}_dist'] = np.nan
            features[f'Is_PDL{i}_Broken'] = 0
        
        if not pd.isna(pdc):
            features[f'PDC{i}_dist'] = normalize_to_ntr(ref_price - pdc, ntr_daily, close_prev)
        else:
            features[f'PDC{i}_dist'] = np.nan
    
    # Nearest broken levels
    broken_above = []
    broken_below = []
    
    for i in range(1, 4):
        if features.get(f'Is_PDH{i}_Broken', 0) == 1 and not pd.isna(features.get(f'PDH{i}')):
            broken_above.append(features[f'PDH{i}'])
        if features.get(f'Is_PDL{i}_Broken', 0) == 1 and not pd.isna(features.get(f'PDL{i}')):
            broken_below.append(features[f'PDL{i}'])
    
    features['Nearest_Broken_Level_Above'] = min(broken_above) if broken_above else np.nan
    features['Nearest_Broken_Level_Below'] = max(broken_below) if broken_below else np.nan
    
    # Level validity range
    features['Level_Validity_Range'] = 0.3 * ntr_daily * close_prev if ntr_daily > 0 else np.nan
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 3: Liquidity Sweep Features
# =============================================================================

def extract_liquidity_sweep_features(df_15m: pd.DataFrame, df_1m: pd.DataFrame, current_time: pd.Timestamp, 
                                     session_features: Dict, pd_features: Dict, close_prev: float, ma_range_15m: float) -> Dict:
    """
    GROUP 3: Liquidity Sweep Features
    
    NO LEAKAGE: Uses only closed candles before current_time.
    """
    features = {}
    
    # Initialize all sweep features
    levels_to_check = [
        ('Asia_High', session_features.get('Asia_High')),
        ('Asia_Low', session_features.get('Asia_Low')),
        ('London_High', session_features.get('London_High')),
        ('London_Low', session_features.get('London_Low')),
        ('NY_High', session_features.get('NY_High')),
        ('NY_Low', session_features.get('NY_Low')),
        ('PDH1', pd_features.get('PDH1')),
        ('PDL1', pd_features.get('PDL1')),
    ]
    
    # Check 15m sweeps
    for level_name, level_price in levels_to_check:
        if pd.isna(level_price) or len(df_15m) < 5:
            features[f'Is_Sweep_{level_name}_15m'] = 0
            features[f'Sweep_Size_{level_name}_15m'] = 0
            features[f'Return_Speed_{level_name}_15m'] = 0
            continue
        
        # Look for sweep in recent 15m candles
        recent_15m = df_15m.tail(20)
        sweep_found = False
        sweep_size = 0
        return_speed = 0
        
        for i in range(len(recent_15m) - 1):
            candle = recent_15m.iloc[i]
            
            # Check for sweep above level
            if 'High' in level_name or 'PDH' in level_name:
                if candle['high'] > level_price and candle['close'] < level_price:
                    sweep_found = True
                    sweep_size = normalize_to_pips(candle['high'] - level_price, close_prev)
                    # Count candles to return
                    for j in range(i + 1, len(recent_15m)):
                        if recent_15m.iloc[j]['close'] < level_price:
                            return_speed = j - i
                            break
                    break
            
            # Check for sweep below level
            if 'Low' in level_name or 'PDL' in level_name:
                if candle['low'] < level_price and candle['close'] > level_price:
                    sweep_found = True
                    sweep_size = normalize_to_pips(level_price - candle['low'], close_prev)
                    for j in range(i + 1, len(recent_15m)):
                        if recent_15m.iloc[j]['close'] > level_price:
                            return_speed = j - i
                            break
                    break
        
        features[f'Is_Sweep_{level_name}_15m'] = 1 if sweep_found else 0
        features[f'Sweep_Size_{level_name}_15m'] = sweep_size
        features[f'Return_Speed_{level_name}_15m'] = return_speed
    
    # Sweep to VR ratio
    if ma_range_15m > 0:
        for level_name, _ in levels_to_check:
            sweep_size = features.get(f'Sweep_Size_{level_name}_15m', 0)
            features[f'Sweep_VR_Ratio_{level_name}'] = (sweep_size * close_prev / 10000) / ma_range_15m if sweep_size > 0 else 0
    
    # 5m and 1m sweeps inside previous 15m candle
    prev_15m_5m = get_previous_15m_candle_5m_data(df_1m, current_time)
    prev_15m_1m = get_previous_15m_candle_1m_data(df_1m, current_time)
    
    # Get previous 15m candle H/L
    if len(df_15m) >= 2:
        prev_15m_high = df_15m.iloc[-2]['high'] if len(df_15m) >= 2 else df_15m.iloc[-1]['high']
        prev_15m_low = df_15m.iloc[-2]['low'] if len(df_15m) >= 2 else df_15m.iloc[-1]['low']
    else:
        prev_15m_high = np.nan
        prev_15m_low = np.nan
    
    # 5m sweep inside previous 15m
    features['Is_5m_Sweep_Prev_15m_High'] = 0
    features['Is_5m_Sweep_Prev_15m_Low'] = 0
    
    if not prev_15m_5m.empty and not pd.isna(prev_15m_high):
        if prev_15m_5m['high'].max() > prev_15m_high:
            features['Is_5m_Sweep_Prev_15m_High'] = 1
        if prev_15m_5m['low'].min() < prev_15m_low:
            features['Is_5m_Sweep_Prev_15m_Low'] = 1
    
    # 1m sweep inside previous 15m
    features['Is_1m_Sweep_In_Prev_15m'] = 0
    features['Sweep_Size_1m_Prev_15m'] = 0
    
    if not prev_15m_1m.empty and len(prev_15m_1m) > 1:
        # Calculate NTR for 1m
        if len(df_1m) > 20:
            recent_1m = df_1m[df_1m.index < current_time].tail(100)
            tr_1m = (recent_1m['high'] - recent_1m['low']).rolling(14).mean().iloc[-1]
            ntr_1m = tr_1m / close_prev if close_prev > 0 else 0
        else:
            ntr_1m = 0
        
        # Check for sweeps in 1m data
        for i in range(1, len(prev_15m_1m) - 1):
            candle = prev_15m_1m.iloc[i]
            prev_candle = prev_15m_1m.iloc[i - 1]
            
            # Sweep above and return
            if candle['high'] > prev_candle['high'] and candle['close'] < prev_candle['high']:
                features['Is_1m_Sweep_In_Prev_15m'] = 1
                sweep_size = candle['high'] - prev_candle['high']
                features['Sweep_Size_1m_Prev_15m'] = normalize_to_ntr(sweep_size, ntr_1m, close_prev) if ntr_1m > 0 else 0
                break
            
            # Sweep below and return
            if candle['low'] < prev_candle['low'] and candle['close'] > prev_candle['low']:
                features['Is_1m_Sweep_In_Prev_15m'] = 1
                sweep_size = prev_candle['low'] - candle['low']
                features['Sweep_Size_1m_Prev_15m'] = normalize_to_ntr(sweep_size, ntr_1m, close_prev) if ntr_1m > 0 else 0
                break
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 4: Swing High/Low & Market Structure
# =============================================================================

def extract_swing_features(df_15m: pd.DataFrame, df_1h: pd.DataFrame, df_4h: pd.DataFrame,
                          ref_price: float, close_prev: float, ntr_15m: float, ntr_1h: float, ntr_4h: float) -> Dict:
    """
    GROUP 4: Swing High/Low & Market Structure
    
    NO LEAKAGE: Uses only closed candles. Swing detection requires PIVOT_LOOKBACK candles on each side.
    """
    features = {}
    
    timeframes = [
        ('15m', df_15m, ntr_15m),
        ('1h', df_1h, ntr_1h),
        ('4h', df_4h, ntr_4h)
    ]
    
    for tf_name, df_tf, ntr in timeframes:
        if len(df_tf) < 10:
            features[f'Last_Swing_High_{tf_name}'] = np.nan
            features[f'Last_Swing_Low_{tf_name}'] = np.nan
            features[f'Swing_High_{tf_name}_dist'] = np.nan
            features[f'Swing_Low_{tf_name}_dist'] = np.nan
            features[f'Is_HH_{tf_name}'] = 0
            features[f'Is_HL_{tf_name}'] = 0
            features[f'Is_LH_{tf_name}'] = 0
            features[f'Is_LL_{tf_name}'] = 0
            features[f'Candles_Since_Last_Swing_{tf_name}'] = np.nan
            continue
        
        # Get swing points
        swing_highs, swing_lows = get_swing_points(df_tf.tail(PATTERN_LOOKBACK))
        
        # Last swing high
        if not swing_highs.empty:
            last_swing_high = swing_highs['price'].iloc[-1]
            last_swing_high_idx = swing_highs.index[-1]
            features[f'Last_Swing_High_{tf_name}'] = last_swing_high
            features[f'Swing_High_{tf_name}_dist'] = normalize_to_ntr(ref_price - last_swing_high, ntr, close_prev)
            
            # Calculate candles since last swing
            candles_since = len(df_tf[df_tf.index > last_swing_high_idx])
            features[f'Candles_Since_Swing_High_{tf_name}'] = candles_since
            
            # HH/LH detection
            if len(swing_highs) >= 2:
                prev_high = swing_highs['price'].iloc[-2]
                features[f'Is_HH_{tf_name}'] = 1 if last_swing_high > prev_high else 0
                features[f'Is_LH_{tf_name}'] = 1 if last_swing_high < prev_high else 0
            else:
                features[f'Is_HH_{tf_name}'] = 0
                features[f'Is_LH_{tf_name}'] = 0
        else:
            features[f'Last_Swing_High_{tf_name}'] = np.nan
            features[f'Swing_High_{tf_name}_dist'] = np.nan
            features[f'Is_HH_{tf_name}'] = 0
            features[f'Is_LH_{tf_name}'] = 0
            features[f'Candles_Since_Swing_High_{tf_name}'] = np.nan
        
        # Last swing low
        if not swing_lows.empty:
            last_swing_low = swing_lows['price'].iloc[-1]
            last_swing_low_idx = swing_lows.index[-1]
            features[f'Last_Swing_Low_{tf_name}'] = last_swing_low
            features[f'Swing_Low_{tf_name}_dist'] = normalize_to_ntr(ref_price - last_swing_low, ntr, close_prev)
            
            candles_since = len(df_tf[df_tf.index > last_swing_low_idx])
            features[f'Candles_Since_Swing_Low_{tf_name}'] = candles_since
            
            # HL/LL detection
            if len(swing_lows) >= 2:
                prev_low = swing_lows['price'].iloc[-2]
                features[f'Is_HL_{tf_name}'] = 1 if last_swing_low > prev_low else 0
                features[f'Is_LL_{tf_name}'] = 1 if last_swing_low < prev_low else 0
            else:
                features[f'Is_HL_{tf_name}'] = 0
                features[f'Is_LL_{tf_name}'] = 0
        else:
            features[f'Last_Swing_Low_{tf_name}'] = np.nan
            features[f'Swing_Low_{tf_name}_dist'] = np.nan
            features[f'Is_HL_{tf_name}'] = 0
            features[f'Is_LL_{tf_name}'] = 0
            features[f'Candles_Since_Swing_Low_{tf_name}'] = np.nan
        
        # Combined candles since last swing
        sh_candles = features.get(f'Candles_Since_Swing_High_{tf_name}', np.nan)
        sl_candles = features.get(f'Candles_Since_Swing_Low_{tf_name}', np.nan)
        if not pd.isna(sh_candles) and not pd.isna(sl_candles):
            features[f'Candles_Since_Last_Swing_{tf_name}'] = min(sh_candles, sl_candles)
        elif not pd.isna(sh_candles):
            features[f'Candles_Since_Last_Swing_{tf_name}'] = sh_candles
        elif not pd.isna(sl_candles):
            features[f'Candles_Since_Last_Swing_{tf_name}'] = sl_candles
        else:
            features[f'Candles_Since_Last_Swing_{tf_name}'] = np.nan
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 5: Break of Structure (BoS) & CHoCH
# =============================================================================

def extract_bos_choch_features(df_15m: pd.DataFrame, df_1h: pd.DataFrame, df_4h: pd.DataFrame, close_prev: float) -> Dict:
    """
    GROUP 5: Break of Structure (BoS) & Change of Character (CHoCH)
    
    BoS: Price breaks previous swing in trend direction
    CHoCH: Price breaks previous swing against trend direction
    
    NO LEAKAGE: Uses only closed candles.
    """
    features = {}
    
    timeframes = [
        ('15m', df_15m),
        ('1h', df_1h),
        ('4h', df_4h)
    ]
    
    for tf_name, df_tf in timeframes:
        if len(df_tf) < 20:
            features[f'BoS_Direction_{tf_name}'] = 0
            features[f'Candles_Since_BoS_{tf_name}'] = np.nan
            features[f'BoS_Size_{tf_name}'] = 0
            features[f'Is_CHoCH_{tf_name}'] = 0
            features[f'Candles_Since_CHoCH_{tf_name}'] = np.nan
            continue
        
        swing_highs, swing_lows = get_swing_points(df_tf.tail(PATTERN_LOOKBACK))
        
        bos_direction = 0
        candles_since_bos = np.nan
        bos_size = 0
        is_choch = 0
        candles_since_choch = np.nan
        
        # Need at least 3 swing points to detect BoS/CHoCH
        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            # Get recent swings
            recent_highs = swing_highs.tail(3)
            recent_lows = swing_lows.tail(3)
            
            # Determine prior trend (HH-HL = bullish, LH-LL = bearish)
            if len(recent_highs) >= 2 and len(recent_lows) >= 2:
                last_high = recent_highs['price'].iloc[-1]
                prev_high = recent_highs['price'].iloc[-2]
                last_low = recent_lows['price'].iloc[-1]
                prev_low = recent_lows['price'].iloc[-2]
                
                was_bullish = last_high > prev_high and last_low > prev_low
                was_bearish = last_high < prev_high and last_low < prev_low
                
                # Check recent price action for BoS/CHoCH
                recent_close = df_tf['close'].iloc[-1]
                
                # Bullish BoS: price breaks above last swing high in bullish trend
                if recent_close > last_high:
                    if was_bullish:
                        bos_direction = 1
                        bos_size = normalize_to_pips(recent_close - last_high, close_prev)
                    else:
                        is_choch = 1
                    
                    # Count candles since break
                    break_idx = df_tf[df_tf['close'] > last_high].index
                    if len(break_idx) > 0:
                        candles_since_bos = len(df_tf[df_tf.index >= break_idx[0]])
                        candles_since_choch = candles_since_bos
                
                # Bearish BoS: price breaks below last swing low in bearish trend
                elif recent_close < last_low:
                    if was_bearish:
                        bos_direction = -1
                        bos_size = normalize_to_pips(last_low - recent_close, close_prev)
                    else:
                        is_choch = 1
                    
                    break_idx = df_tf[df_tf['close'] < last_low].index
                    if len(break_idx) > 0:
                        candles_since_bos = len(df_tf[df_tf.index >= break_idx[0]])
                        candles_since_choch = candles_since_bos
        
        features[f'BoS_Direction_{tf_name}'] = bos_direction
        features[f'Candles_Since_BoS_{tf_name}'] = candles_since_bos
        features[f'BoS_Size_{tf_name}'] = bos_size
        features[f'Is_CHoCH_{tf_name}'] = is_choch
        features[f'Candles_Since_CHoCH_{tf_name}'] = candles_since_choch
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 6: Trend Lines
# =============================================================================

def extract_trend_line_features(df_15m: pd.DataFrame, ref_price: float, close_prev: float, ma_range_15m: float) -> Dict:
    """
    GROUP 6: Trend Lines
    
    NO LEAKAGE: Uses only closed candles. Requires at least 3 swing points.
    """
    features = {}
    
    if len(df_15m) < 20:
        features['Bullish_TL_Valid'] = 0
        features['Bearish_TL_Valid'] = 0
        features['Distance_From_Bullish_TL'] = np.nan
        features['Distance_From_Bearish_TL'] = np.nan
        features['TL_Touch_Count_Bullish'] = 0
        features['TL_Touch_Count_Bearish'] = 0
        features['Is_TL_Broken_Bullish'] = 0
        features['Is_TL_Broken_Bearish'] = 0
        features['TL_Slope_Bullish'] = 0
        features['TL_Slope_Bearish'] = 0
        features['Is_Third_Touch_Bullish'] = 0
        features['Is_Third_Touch_Bearish'] = 0
        return features
    
    swing_highs, swing_lows = get_swing_points(df_15m.tail(PATTERN_LOOKBACK))
    
    # Bullish trend line (connecting swing lows)
    bullish_tl = fit_trend_line(swing_lows)
    if bullish_tl and bullish_tl['valid']:
        features['Bullish_TL_Valid'] = 1
        features['TL_Touch_Count_Bullish'] = bullish_tl['touches']
        
        # Calculate current trend line value
        n_candles_since_start = len(df_15m) - len(swing_lows) + bullish_tl['last_x']
        current_tl_value = bullish_tl['slope'] * n_candles_since_start + bullish_tl['intercept']
        
        distance = ref_price - current_tl_value
        ntr_15m = ma_range_15m / close_prev if close_prev > 0 else 0.001
        features['Distance_From_Bullish_TL'] = distance / (ntr_15m * close_prev) if ntr_15m > 0 else np.nan
        
        features['Is_TL_Broken_Bullish'] = 1 if ref_price < current_tl_value else 0
        features['TL_Slope_Bullish'] = bullish_tl['slope'] / (5 * ma_range_15m) if ma_range_15m > 0 else 0
        features['Is_Third_Touch_Bullish'] = 1 if bullish_tl['touches'] == 3 else 0
    else:
        features['Bullish_TL_Valid'] = 0
        features['Distance_From_Bullish_TL'] = np.nan
        features['TL_Touch_Count_Bullish'] = 0
        features['Is_TL_Broken_Bullish'] = 0
        features['TL_Slope_Bullish'] = 0
        features['Is_Third_Touch_Bullish'] = 0
    
    # Bearish trend line (connecting swing highs)
    bearish_tl = fit_trend_line(swing_highs)
    if bearish_tl and bearish_tl['valid']:
        features['Bearish_TL_Valid'] = 1
        features['TL_Touch_Count_Bearish'] = bearish_tl['touches']
        
        n_candles_since_start = len(df_15m) - len(swing_highs) + bearish_tl['last_x']
        current_tl_value = bearish_tl['slope'] * n_candles_since_start + bearish_tl['intercept']
        
        distance = ref_price - current_tl_value
        ntr_15m = ma_range_15m / close_prev if close_prev > 0 else 0.001
        features['Distance_From_Bearish_TL'] = distance / (ntr_15m * close_prev) if ntr_15m > 0 else np.nan
        
        features['Is_TL_Broken_Bearish'] = 1 if ref_price > current_tl_value else 0
        features['TL_Slope_Bearish'] = bearish_tl['slope'] / (5 * ma_range_15m) if ma_range_15m > 0 else 0
        features['Is_Third_Touch_Bearish'] = 1 if bearish_tl['touches'] == 3 else 0
    else:
        features['Bearish_TL_Valid'] = 0
        features['Distance_From_Bearish_TL'] = np.nan
        features['TL_Touch_Count_Bearish'] = 0
        features['Is_TL_Broken_Bearish'] = 0
        features['TL_Slope_Bearish'] = 0
        features['Is_Third_Touch_Bearish'] = 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 7: Fair Value Gap / Imbalance (15m)
# =============================================================================

def extract_fvg_features(df_15m: pd.DataFrame, ref_price: float, close_prev: float, ma_range_15m: float, ntr_15m: float) -> Dict:
    """
    GROUP 7: Fair Value Gap / Imbalance (15m)
    
    NO LEAKAGE: Uses only closed candles. FVG detected from candle pattern.
    """
    features = {}
    
    if len(df_15m) < 5:
        features['FVG_Bullish_Count'] = 0
        features['FVG_Bearish_Count'] = 0
        features['Largest_FVG_Size'] = 0
        features['Largest_FVG_Size_Normalized'] = 0
        features['Nearest_FVG_Distance'] = np.nan
        features['Is_Largest_FVG_Filled'] = 0
        features['FVG_to_VR_Ratio'] = 0
        return features
    
    fvgs = detect_fvg(df_15m, PATTERN_LOOKBACK)
    
    bullish_fvgs = [f for f in fvgs if f['type'] == 'bullish' and not f['filled']]
    bearish_fvgs = [f for f in fvgs if f['type'] == 'bearish' and not f['filled']]
    
    features['FVG_Bullish_Count'] = len(bullish_fvgs)
    features['FVG_Bearish_Count'] = len(bearish_fvgs)
    
    all_unfilled = bullish_fvgs + bearish_fvgs
    
    if all_unfilled:
        # Largest unfilled FVG
        largest = max(all_unfilled, key=lambda x: x['size'])
        features['Largest_FVG_Size'] = largest['size']
        features['Largest_FVG_Size_Normalized'] = normalize_to_pips(largest['size'], close_prev)
        features['Is_Largest_FVG_Filled'] = 0  # By definition, we're looking at unfilled
        
        # FVG to VR ratio
        if ma_range_15m > 0:
            features['FVG_to_VR_Ratio'] = largest['size'] / ma_range_15m
        else:
            features['FVG_to_VR_Ratio'] = 0
        
        # Nearest unfilled FVG distance
        distances = []
        for fvg in all_unfilled:
            mid_point = (fvg['gap_top'] + fvg['gap_bottom']) / 2
            distances.append(abs(ref_price - mid_point))
        
        nearest_dist = min(distances)
        if ntr_15m > 0:
            features['Nearest_FVG_Distance'] = nearest_dist / (ntr_15m * close_prev)
        else:
            features['Nearest_FVG_Distance'] = np.nan
    else:
        features['Largest_FVG_Size'] = 0
        features['Largest_FVG_Size_Normalized'] = 0
        features['Is_Largest_FVG_Filled'] = 1
        features['FVG_to_VR_Ratio'] = 0
        features['Nearest_FVG_Distance'] = np.nan
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 8: 1m Candle Microstructure
# =============================================================================

def extract_1m_microstructure_features(df_1m: pd.DataFrame, current_time: pd.Timestamp, close_prev: float) -> Dict:
    """
    GROUP 8: 1m Candle Microstructure (INSIDE PREVIOUS 15m candle only)
    
    NO LEAKAGE: Uses only 1m candles inside the PREVIOUS 15m candle (closed).
    """
    features = {}
    
    prev_15m_1m = get_previous_15m_candle_1m_data(df_1m, current_time)
    
    if prev_15m_1m.empty:
        features['Bull_1m_Count'] = 0
        features['Bear_1m_Count'] = 0
        features['Largest_1m_Range'] = 0
        features['Largest_1m_Range_Normalized'] = 0
        features['Momentum_Profile_1m'] = 0
        return features
    
    # Count bullish and bearish 1m candles
    directions = (prev_15m_1m['close'] - prev_15m_1m['open'])
    features['Bull_1m_Count'] = int((directions > 0).sum())
    features['Bear_1m_Count'] = int((directions < 0).sum())
    
    # Largest 1m range
    ranges = prev_15m_1m['high'] - prev_15m_1m['low']
    features['Largest_1m_Range'] = ranges.max()
    
    # Normalize to NTR_1m
    recent_1m = df_1m[df_1m.index < current_time].tail(100)
    if len(recent_1m) > 14:
        ntr_1m = calculate_atr(recent_1m, 14).iloc[-1] / close_prev if close_prev > 0 else 0
        features['Largest_1m_Range_Normalized'] = ranges.max() / (ntr_1m * close_prev) if ntr_1m > 0 else 0
    else:
        features['Largest_1m_Range_Normalized'] = 0
    
    # Momentum profile: std(returns) / mean(abs(returns))
    returns_1m = prev_15m_1m['close'].pct_change().dropna()
    if len(returns_1m) > 1:
        std_returns = returns_1m.std()
        mean_abs_returns = returns_1m.abs().mean()
        features['Momentum_Profile_1m'] = std_returns / mean_abs_returns if mean_abs_returns > 0 else 0
    else:
        features['Momentum_Profile_1m'] = 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 9: 5m Candle Structure
# =============================================================================

def extract_5m_structure_features(df_1m: pd.DataFrame, df_15m: pd.DataFrame, current_time: pd.Timestamp) -> Dict:
    """
    GROUP 9: 5m Candle Structure (INSIDE PREVIOUS 15m candle only)
    
    NO LEAKAGE: Uses only 5m candles inside the PREVIOUS 15m candle (closed).
    """
    features = {}
    
    prev_15m_5m = get_previous_15m_candle_5m_data(df_1m, current_time)
    
    if len(prev_15m_5m) < 3:
        for i in range(1, 4):
            features[f'Direction_5m_{i}'] = 0
            features[f'Body_Range_5m_{i}'] = 0
        features['Is_Third_5m_Confirms'] = 0
        features['Is_Sweep_In_5m'] = 0
        features['Structure_Pattern_5m'] = 0
        return features
    
    # Last 3 5m candles (most recent first)
    last_3_5m = prev_15m_5m.tail(3)
    
    directions = []
    for i, (_, candle) in enumerate(last_3_5m.iterrows(), 1):
        direction = 1 if candle['close'] > candle['open'] else -1
        directions.append(direction)
        features[f'Direction_5m_{i}'] = direction
        features[f'Body_Range_5m_{i}'] = abs(candle['close'] - candle['open'])
    
    # Check if third 5m confirms (same direction as first two)
    if len(directions) == 3:
        features['Is_Third_5m_Confirms'] = 1 if directions[0] == directions[1] == directions[2] else 0
    else:
        features['Is_Third_5m_Confirms'] = 0
    
    # Structure pattern encoding (UUU, UUD, UDU, UDD, DUU, DUD, DDU, DDD)
    # U=1, D=0; convert to integer
    if len(directions) == 3:
        pattern = sum([(1 if d == 1 else 0) << (2 - i) for i, d in enumerate(directions)])
        features['Structure_Pattern_5m'] = pattern
    else:
        features['Structure_Pattern_5m'] = 0
    
    # Check for sweep of previous 15m H/L in 5m candles
    features['Is_Sweep_In_5m'] = 0
    if len(df_15m) >= 2:
        # Get the 15m candle before the previous one
        prev_prev_15m = df_15m.iloc[-2] if len(df_15m) >= 2 else None
        if prev_prev_15m is not None:
            prev_prev_high = prev_prev_15m['high']
            prev_prev_low = prev_prev_15m['low']
            
            # Check if 5m swept the previous 15m levels
            if prev_15m_5m['high'].max() > prev_prev_high or prev_15m_5m['low'].min() < prev_prev_low:
                features['Is_Sweep_In_5m'] = 1
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 10: Last 5 Closed 15m Candles
# =============================================================================

def extract_15m_candle_features(df_15m: pd.DataFrame) -> Dict:
    """
    GROUP 10: Last 5 Closed 15m Candles
    
    NO LEAKAGE: Uses only closed 15m candles.
    """
    features = {}
    
    if len(df_15m) < 5:
        for i in range(1, 6):
            features[f'Direction_15m_{i}'] = 0
            features[f'Body_Range_15m_{i}'] = 0
            features[f'Upper_Wick_Range_15m_{i}'] = 0
            features[f'Lower_Wick_Range_15m_{i}'] = 0
            features[f'Range_RPR_15m_{i}'] = 0.5
        features['Direction_Streak_15m'] = 0
        features['Is_Pin_Bar_15m_1'] = 0
        features['Is_Engulfing_15m_1'] = 0
        features['Is_Inside_Bar_15m_1'] = 0
        features['Is_Marubozu_15m_1'] = 0
        features['Is_Doji_15m_1'] = 0
        return features
    
    last_5 = df_15m.tail(5)
    
    # Calculate range percentile rank
    if len(df_15m) >= 100:
        ranges_100 = (df_15m['high'] - df_15m['low']).tail(100)
    else:
        ranges_100 = df_15m['high'] - df_15m['low']
    
    # For each of last 5 candles
    for i in range(1, 6):
        idx = -i
        if len(last_5) >= i:
            candle = df_15m.iloc[idx]
            
            direction = 1 if candle['close'] > candle['open'] else -1
            body = abs(candle['close'] - candle['open'])
            upper_wick = candle['high'] - max(candle['open'], candle['close'])
            lower_wick = min(candle['open'], candle['close']) - candle['low']
            total_range = candle['high'] - candle['low']
            
            features[f'Direction_15m_{i}'] = direction
            features[f'Body_Range_15m_{i}'] = body
            features[f'Upper_Wick_Range_15m_{i}'] = upper_wick
            features[f'Lower_Wick_Range_15m_{i}'] = lower_wick
            
            # Range percentile rank
            rpr = (ranges_100 < total_range).mean()
            features[f'Range_RPR_15m_{i}'] = rpr
        else:
            features[f'Direction_15m_{i}'] = 0
            features[f'Body_Range_15m_{i}'] = 0
            features[f'Upper_Wick_Range_15m_{i}'] = 0
            features[f'Lower_Wick_Range_15m_{i}'] = 0
            features[f'Range_RPR_15m_{i}'] = 0.5
    
    # Direction streak
    directions = [features[f'Direction_15m_{i}'] for i in range(1, 6)]
    streak = 1
    for i in range(1, len(directions)):
        if directions[i] == directions[0]:
            streak += 1
        else:
            break
    features['Direction_Streak_15m'] = streak
    
    # Candle patterns on last closed 15m
    last_candle = df_15m.iloc[-1]
    features['Is_Pin_Bar_15m_1'] = 1 if is_pin_bar(last_candle) else 0
    features['Is_Marubozu_15m_1'] = 1 if is_marubozu(last_candle) else 0
    features['Is_Doji_15m_1'] = 1 if is_doji(last_candle) else 0
    
    if len(df_15m) >= 2:
        prev_candle = df_15m.iloc[-2]
        features['Is_Engulfing_15m_1'] = abs(is_engulfing(last_candle, prev_candle))
        features['Is_Inside_Bar_15m_1'] = 1 if is_inside_bar(last_candle, prev_candle) else 0
    else:
        features['Is_Engulfing_15m_1'] = 0
        features['Is_Inside_Bar_15m_1'] = 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 11: Last 3 Closed 1h Candles
# =============================================================================

def extract_1h_candle_features(df_1h: pd.DataFrame, ref_price: float, close_prev: float, ntr_1h: float, current_time: pd.Timestamp) -> Dict:
    """
    GROUP 11: Last 3 Closed 1h Candles
    
    NO LEAKAGE: Uses only closed 1h candles.
    """
    features = {}
    
    if len(df_1h) < 3:
        for i in range(1, 4):
            features[f'Direction_1h_{i}'] = 0
            features[f'Body_Range_1h_{i}'] = 0
            features[f'Upper_Wick_Range_1h_{i}'] = 0
            features[f'Lower_Wick_Range_1h_{i}'] = 0
            features[f'High_1h_{i}_dist'] = np.nan
            features[f'Low_1h_{i}_dist'] = np.nan
        features['Position_In_1h_Candle'] = 1
        features['EMA8_1h_dist'] = np.nan
        features['EMA21_1h_dist'] = np.nan
        return features
    
    last_3 = df_1h.tail(3)
    
    for i in range(1, 4):
        idx = -i
        candle = df_1h.iloc[idx]
        
        direction = 1 if candle['close'] > candle['open'] else -1
        body = abs(candle['close'] - candle['open'])
        upper_wick = candle['high'] - max(candle['open'], candle['close'])
        lower_wick = min(candle['open'], candle['close']) - candle['low']
        
        features[f'Direction_1h_{i}'] = direction
        features[f'Body_Range_1h_{i}'] = body
        features[f'Upper_Wick_Range_1h_{i}'] = upper_wick
        features[f'Lower_Wick_Range_1h_{i}'] = lower_wick
        
        # Distance from current price to H/L
        if ntr_1h > 0:
            features[f'High_1h_{i}_dist'] = normalize_to_ntr(ref_price - candle['high'], ntr_1h, close_prev)
            features[f'Low_1h_{i}_dist'] = normalize_to_ntr(ref_price - candle['low'], ntr_1h, close_prev)
        else:
            features[f'High_1h_{i}_dist'] = np.nan
            features[f'Low_1h_{i}_dist'] = np.nan
    
    # Position in 1h candle (1-4 for 15m candles)
    current_1h_start = current_time.floor('1h')
    minutes_since_1h_start = (current_time - current_1h_start).total_seconds() / 60
    position = int(minutes_since_1h_start // 15) + 1
    features['Position_In_1h_Candle'] = min(position, 4)
    
    # EMA distances
    if len(df_1h) > 21:
        ema8 = calculate_ema(df_1h['close'], 8).iloc[-1]
        ema21 = calculate_ema(df_1h['close'], 21).iloc[-1]
        
        if ntr_1h > 0:
            features['EMA8_1h_dist'] = normalize_to_pips(ref_price - ema8, close_prev) / (ntr_1h * 10000)
            features['EMA21_1h_dist'] = normalize_to_pips(ref_price - ema21, close_prev) / (ntr_1h * 10000)
        else:
            features['EMA8_1h_dist'] = np.nan
            features['EMA21_1h_dist'] = np.nan
    else:
        features['EMA8_1h_dist'] = np.nan
        features['EMA21_1h_dist'] = np.nan
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 12: Last 3 Closed 4h Candles
# =============================================================================

def extract_4h_candle_features(df_4h: pd.DataFrame, ref_price: float, close_prev: float, ntr_4h: float, current_time: pd.Timestamp) -> Dict:
    """
    GROUP 12: Last 3 Closed 4h Candles
    
    NO LEAKAGE: Uses only closed 4h candles.
    """
    features = {}
    
    if len(df_4h) < 3:
        for i in range(1, 4):
            features[f'Direction_4h_{i}'] = 0
            features[f'Body_Range_4h_{i}'] = 0
            features[f'Upper_Wick_Range_4h_{i}'] = 0
            features[f'Lower_Wick_Range_4h_{i}'] = 0
            features[f'High_4h_{i}_dist'] = np.nan
            features[f'Low_4h_{i}_dist'] = np.nan
        features['Position_In_4h_Candle'] = 1
        features['EMA50_4h_dist'] = np.nan
        return features
    
    for i in range(1, 4):
        idx = -i
        candle = df_4h.iloc[idx]
        
        direction = 1 if candle['close'] > candle['open'] else -1
        body = abs(candle['close'] - candle['open'])
        upper_wick = candle['high'] - max(candle['open'], candle['close'])
        lower_wick = min(candle['open'], candle['close']) - candle['low']
        
        features[f'Direction_4h_{i}'] = direction
        features[f'Body_Range_4h_{i}'] = body
        features[f'Upper_Wick_Range_4h_{i}'] = upper_wick
        features[f'Lower_Wick_Range_4h_{i}'] = lower_wick
        
        if ntr_4h > 0:
            features[f'High_4h_{i}_dist'] = normalize_to_ntr(ref_price - candle['high'], ntr_4h, close_prev)
            features[f'Low_4h_{i}_dist'] = normalize_to_ntr(ref_price - candle['low'], ntr_4h, close_prev)
        else:
            features[f'High_4h_{i}_dist'] = np.nan
            features[f'Low_4h_{i}_dist'] = np.nan
    
    # Position in 4h candle (1-16 for 15m candles)
    current_4h_start = current_time.floor('4h')
    minutes_since_4h_start = (current_time - current_4h_start).total_seconds() / 60
    position = int(minutes_since_4h_start // 15) + 1
    features['Position_In_4h_Candle'] = min(position, 16)
    
    # EMA50 distance
    if len(df_4h) > 50:
        ema50 = calculate_ema(df_4h['close'], 50).iloc[-1]
        if ntr_4h > 0:
            features['EMA50_4h_dist'] = normalize_to_pips(ref_price - ema50, close_prev) / (ntr_4h * 10000)
        else:
            features['EMA50_4h_dist'] = np.nan
    else:
        features['EMA50_4h_dist'] = np.nan
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 13: Last 3 Closed Daily Candles
# =============================================================================

def extract_daily_candle_features(df_daily: pd.DataFrame, ref_price: float, close_prev: float, ntr_daily: float, current_time: pd.Timestamp) -> Dict:
    """
    GROUP 13: Last 3 Closed Daily Candles
    
    NO LEAKAGE: Uses only closed daily candles.
    """
    features = {}
    
    if len(df_daily) < 3:
        for i in range(1, 4):
            features[f'Direction_Daily_{i}'] = 0
            features[f'Body_Range_Daily_{i}'] = 0
            features[f'Upper_Wick_Range_Daily_{i}'] = 0
            features[f'Lower_Wick_Range_Daily_{i}'] = 0
        features['Position_In_Daily_Candle'] = 1
        return features
    
    for i in range(1, 4):
        idx = -i
        candle = df_daily.iloc[idx]
        
        direction = 1 if candle['close'] > candle['open'] else -1
        body = abs(candle['close'] - candle['open'])
        upper_wick = candle['high'] - max(candle['open'], candle['close'])
        lower_wick = min(candle['open'], candle['close']) - candle['low']
        
        features[f'Direction_Daily_{i}'] = direction
        features[f'Body_Range_Daily_{i}'] = body
        features[f'Upper_Wick_Range_Daily_{i}'] = upper_wick
        features[f'Lower_Wick_Range_Daily_{i}'] = lower_wick
    
    # Position in daily candle (1-96 for 15m candles in a day)
    current_day_start = current_time.normalize()
    minutes_since_day_start = (current_time - current_day_start).total_seconds() / 60
    position = int(minutes_since_day_start // 15) + 1
    features['Position_In_Daily_Candle'] = min(position, 96)
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 14: Multi-Timeframe Trend Alignment
# =============================================================================

def extract_mtf_alignment_features(df_1h: pd.DataFrame, df_4h: pd.DataFrame, df_daily: pd.DataFrame) -> Dict:
    """
    GROUP 14: Multi-Timeframe Trend Alignment
    
    NO LEAKAGE: Uses only closed candles.
    """
    features = {}
    
    # 1h trend: EMA8 vs EMA21
    if len(df_1h) > 21:
        ema8_1h = calculate_ema(df_1h['close'], 8).iloc[-1]
        ema21_1h = calculate_ema(df_1h['close'], 21).iloc[-1]
        features['Trend_1h'] = 1 if ema8_1h > ema21_1h else -1
    else:
        features['Trend_1h'] = 0
    
    # 4h trend: based on EMA50
    if len(df_4h) > 50:
        ema50_4h = calculate_ema(df_4h['close'], 50).iloc[-1]
        recent_close = df_4h['close'].iloc[-1]
        features['Trend_4h'] = 1 if recent_close > ema50_4h else -1
    else:
        features['Trend_4h'] = 0
    
    # Daily trend: based on last 3 daily candle directions
    if len(df_daily) >= 3:
        daily_directions = []
        for i in range(-3, 0):
            candle = df_daily.iloc[i]
            daily_directions.append(1 if candle['close'] > candle['open'] else -1)
        
        # Majority direction
        sum_dirs = sum(daily_directions)
        features['Trend_Daily'] = 1 if sum_dirs > 0 else (-1 if sum_dirs < 0 else 0)
    else:
        features['Trend_Daily'] = 0
    
    # Alignment score
    features['Alignment_Score'] = features['Trend_1h'] + features['Trend_4h'] + features['Trend_Daily']
    
    # All aligned
    if features['Trend_1h'] == features['Trend_4h'] == features['Trend_Daily'] != 0:
        features['Is_All_Aligned'] = 1
    else:
        features['Is_All_Aligned'] = 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 15: Chart Patterns (15m, closed candles only)
# =============================================================================

def extract_chart_pattern_features(df_15m: pd.DataFrame, ref_price: float, ntr_15m: float, close_prev: float) -> Dict:
    """
    GROUP 15: Chart Patterns (15m, closed candles only)
    
    NO LEAKAGE: Uses only closed 15m candles within PATTERN_LOOKBACK window.
    """
    features = {}
    
    if len(df_15m) < 20:
        features['Is_Double_Top'] = 0
        features['Is_Double_Bottom'] = 0
        features['Is_Head_Shoulders'] = 0
        features['Is_Inv_Head_Shoulders'] = 0
        features['Is_Ascending_Triangle'] = 0
        features['Is_Descending_Triangle'] = 0
        features['Is_Pattern_Broken_DT'] = 0
        features['Is_Pattern_Broken_DB'] = 0
        features['Distance_From_DT_Breakpoint'] = np.nan
        features['Distance_From_DB_Breakpoint'] = np.nan
        return features
    
    df_pattern = df_15m.tail(PATTERN_LOOKBACK)
    swing_highs, swing_lows = get_swing_points(df_pattern)
    
    # Double Top
    is_dt, dt_level = detect_double_top(swing_highs)
    features['Is_Double_Top'] = 1 if is_dt else 0
    if is_dt:
        features['Is_Pattern_Broken_DT'] = 1 if ref_price > dt_level else 0
        features['Distance_From_DT_Breakpoint'] = normalize_to_ntr(ref_price - dt_level, ntr_15m, close_prev) if ntr_15m > 0 else np.nan
    else:
        features['Is_Pattern_Broken_DT'] = 0
        features['Distance_From_DT_Breakpoint'] = np.nan
    
    # Double Bottom
    is_db, db_level = detect_double_bottom(swing_lows)
    features['Is_Double_Bottom'] = 1 if is_db else 0
    if is_db:
        features['Is_Pattern_Broken_DB'] = 1 if ref_price < db_level else 0
        features['Distance_From_DB_Breakpoint'] = normalize_to_ntr(ref_price - db_level, ntr_15m, close_prev) if ntr_15m > 0 else np.nan
    else:
        features['Is_Pattern_Broken_DB'] = 0
        features['Distance_From_DB_Breakpoint'] = np.nan
    
    # Head and Shoulders
    is_hs, hs_neckline = detect_head_shoulders(swing_highs)
    features['Is_Head_Shoulders'] = 1 if is_hs else 0
    
    # Inverse Head and Shoulders
    is_ihs, ihs_neckline = detect_inverse_head_shoulders(swing_lows)
    features['Is_Inv_Head_Shoulders'] = 1 if is_ihs else 0
    
    # Triangles
    features['Is_Ascending_Triangle'] = 1 if detect_ascending_triangle(swing_highs, swing_lows) else 0
    features['Is_Descending_Triangle'] = 1 if detect_descending_triangle(swing_highs, swing_lows) else 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 16: EMA Features (15m and higher TFs)
# =============================================================================

def extract_ema_features(df_15m: pd.DataFrame, df_1h: pd.DataFrame, ref_price: float, close_prev: float, 
                        ma_range_15m: float, ntr_1h: float) -> Dict:
    """
    GROUP 16: EMA Features (15m and higher TFs)
    
    NO LEAKAGE: EMAs calculated on closed candles only.
    """
    features = {}
    
    # 15m EMAs
    if len(df_15m) > 50:
        ema8_15m = calculate_ema(df_15m['close'], 8).iloc[-1]
        ema21_15m = calculate_ema(df_15m['close'], 21).iloc[-1]
        ema50_15m = calculate_ema(df_15m['close'], 50).iloc[-1]
        
        features['EMA8_15m_dist'] = normalize_to_pips(ref_price - ema8_15m, close_prev)
        features['EMA21_15m_dist'] = normalize_to_pips(ref_price - ema21_15m, close_prev)
        features['EMA50_15m_dist'] = normalize_to_pips(ref_price - ema50_15m, close_prev)
        
        # EMA Stack
        features['EMA_Stack_Bullish_15m'] = 1 if ema8_15m > ema21_15m > ema50_15m else 0
        features['EMA_Stack_Bearish_15m'] = 1 if ema8_15m < ema21_15m < ema50_15m else 0
        
        # EMA8 slope (using index -1 and -6 for closed candles)
        if len(df_15m) > 55:
            ema8_series = calculate_ema(df_15m['close'], 8)
            ema8_slope = (ema8_series.iloc[-1] - ema8_series.iloc[-6]) / (5 * ma_range_15m) if ma_range_15m > 0 else 0
            features['EMA8_Slope_15m'] = ema8_slope
        else:
            features['EMA8_Slope_15m'] = 0
    else:
        features['EMA8_15m_dist'] = np.nan
        features['EMA21_15m_dist'] = np.nan
        features['EMA50_15m_dist'] = np.nan
        features['EMA_Stack_Bullish_15m'] = 0
        features['EMA_Stack_Bearish_15m'] = 0
        features['EMA8_Slope_15m'] = 0
    
    # 1h EMAs
    if len(df_1h) > 200:
        ema50_1h = calculate_ema(df_1h['close'], 50).iloc[-1]
        ema200_1h = calculate_ema(df_1h['close'], 200).iloc[-1]
        
        if ntr_1h > 0:
            features['EMA50_1h_dist'] = normalize_to_pips(ref_price - ema50_1h, close_prev) / (ntr_1h * 10000)
            features['EMA200_1h_dist'] = normalize_to_pips(ref_price - ema200_1h, close_prev) / (ntr_1h * 10000)
        else:
            features['EMA50_1h_dist'] = np.nan
            features['EMA200_1h_dist'] = np.nan
    else:
        features['EMA50_1h_dist'] = np.nan
        features['EMA200_1h_dist'] = np.nan
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 17: RSI Features
# =============================================================================

def extract_rsi_features(df_15m: pd.DataFrame, df_1h: pd.DataFrame, df_4h: pd.DataFrame) -> Dict:
    """
    GROUP 17: RSI Features
    
    NO LEAKAGE: RSI calculated on closed candles only.
    """
    features = {}
    
    # RSI 14 for each timeframe
    for tf_name, df_tf in [('15m', df_15m), ('1h', df_1h), ('4h', df_4h)]:
        if len(df_tf) > 14:
            rsi = calculate_rsi(df_tf['close'], 14).iloc[-1]
            features[f'RSI14_{tf_name}'] = rsi
        else:
            features[f'RSI14_{tf_name}'] = 50.0  # Neutral default
    
    # Divergence detection on 15m
    features['Is_Bullish_Divergence_15m'] = 0
    features['Is_Bearish_Divergence_15m'] = 0
    
    if len(df_15m) > 30:
        swing_highs, swing_lows = get_swing_points(df_15m.tail(50))
        rsi_series = calculate_rsi(df_15m['close'], 14)
        
        # Bullish divergence: price LL but RSI HL
        if len(swing_lows) >= 2:
            last_low = swing_lows['price'].iloc[-1]
            prev_low = swing_lows['price'].iloc[-2]
            last_low_idx = swing_lows.index[-1]
            prev_low_idx = swing_lows.index[-2]
            
            if last_low_idx in rsi_series.index and prev_low_idx in rsi_series.index:
                rsi_at_last = rsi_series.loc[last_low_idx]
                rsi_at_prev = rsi_series.loc[prev_low_idx]
                
                if last_low < prev_low and rsi_at_last > rsi_at_prev:
                    features['Is_Bullish_Divergence_15m'] = 1
        
        # Bearish divergence: price HH but RSI LH
        if len(swing_highs) >= 2:
            last_high = swing_highs['price'].iloc[-1]
            prev_high = swing_highs['price'].iloc[-2]
            last_high_idx = swing_highs.index[-1]
            prev_high_idx = swing_highs.index[-2]
            
            if last_high_idx in rsi_series.index and prev_high_idx in rsi_series.index:
                rsi_at_last = rsi_series.loc[last_high_idx]
                rsi_at_prev = rsi_series.loc[prev_high_idx]
                
                if last_high > prev_high and rsi_at_last < rsi_at_prev:
                    features['Is_Bearish_Divergence_15m'] = 1
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 18: Volatility Features
# =============================================================================

def extract_volatility_features(df_1m: pd.DataFrame, df_15m: pd.DataFrame, df_1h: pd.DataFrame, 
                               df_4h: pd.DataFrame, df_daily: pd.DataFrame, close_prev: float) -> Dict:
    """
    GROUP 18: Volatility Features
    
    NO LEAKAGE: All calculations on closed candles.
    """
    features = {}
    
    # NTR (Normalized True Range = ATR/close) for each timeframe
    for tf_name, df_tf in [('1m', df_1m), ('15m', df_15m), ('1h', df_1h), ('4h', df_4h), ('Daily', df_daily)]:
        if len(df_tf) > 14:
            atr = calculate_atr(df_tf, 14).iloc[-1]
            ntr = atr / close_prev if close_prev > 0 else 0
            features[f'NTR_{tf_name}'] = ntr
        else:
            features[f'NTR_{tf_name}'] = np.nan
    
    # VR_15m: Range of last closed 15m / MA(Range_15m, 20)
    if len(df_15m) > 20:
        last_range = df_15m['high'].iloc[-1] - df_15m['low'].iloc[-1]
        ma_range = (df_15m['high'] - df_15m['low']).tail(20).mean()
        features['VR_15m'] = last_range / ma_range if ma_range > 0 else 1.0
    else:
        features['VR_15m'] = 1.0
    
    # RPR_15m: Percentile rank of last range in last 100
    if len(df_15m) > 100:
        ranges_100 = (df_15m['high'] - df_15m['low']).tail(100)
        last_range = ranges_100.iloc[-1]
        features['RPR_15m'] = (ranges_100 < last_range).mean()
    elif len(df_15m) > 1:
        ranges = df_15m['high'] - df_15m['low']
        features['RPR_15m'] = (ranges < ranges.iloc[-1]).mean()
    else:
        features['RPR_15m'] = 0.5
    
    # Garman-Klass volatility
    if len(df_15m) >= 20:
        features['GK_15m'] = calculate_garman_klass(df_15m, 20)
    else:
        features['GK_15m'] = np.nan
    
    # Bollinger Bands width
    if len(df_15m) > 20:
        upper, _, lower = calculate_bollinger_bands(df_15m['close'], 20)
        bb_width = (upper.iloc[-1] - lower.iloc[-1]) / close_prev if close_prev > 0 else 0
        features['BB_Width_15m'] = bb_width
        
        # BB Squeeze: width < 20th percentile of last 100 widths
        bb_widths = (upper - lower).tail(100) / close_prev
        squeeze_threshold = bb_widths.quantile(0.2)
        features['BB_Squeeze_15m'] = 1 if bb_width < squeeze_threshold else 0
    else:
        features['BB_Width_15m'] = np.nan
        features['BB_Squeeze_15m'] = 0
    
    # Price compression: RPR < 0.2 for last 10 closed 15m candles
    if len(df_15m) > 110:
        ranges_100 = (df_15m['high'] - df_15m['low']).tail(100)
        last_10_ranges = ranges_100.tail(10)
        rprs = [(ranges_100.iloc[:-10] < r).mean() for r in last_10_ranges]
        features['Price_Compression_15m'] = 1 if all(rpr < 0.2 for rpr in rprs) else 0
    else:
        features['Price_Compression_15m'] = 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 19: Kill Zone & Session Time Features
# =============================================================================

def extract_kill_zone_features(current_time: pd.Timestamp) -> Dict:
    """
    GROUP 19: Kill Zone & Session Time Features
    
    NO LEAKAGE: Based on current_time only (known at prediction time).
    """
    features = {}
    
    hour = current_time.hour
    minute = current_time.minute
    
    # Determine which kill zone (0=outside, 1=Asian, 2=London, 3=NY, 4=London Close)
    which_kz = 0
    kz_start = None
    
    if KILL_ZONES['asian'][0] <= hour < KILL_ZONES['asian'][1]:
        which_kz = 1
        kz_start = KILL_ZONES['asian'][0]
    elif KILL_ZONES['london'][0] <= hour < KILL_ZONES['london'][1]:
        which_kz = 2
        kz_start = KILL_ZONES['london'][0]
    elif KILL_ZONES['ny'][0] <= hour < KILL_ZONES['ny'][1]:
        which_kz = 3
        kz_start = KILL_ZONES['ny'][0]
    elif KILL_ZONES['london_close'][0] <= hour < KILL_ZONES['london_close'][1]:
        which_kz = 4
        kz_start = KILL_ZONES['london_close'][0]
    
    features['Which_Kill_Zone'] = which_kz
    features['Is_In_Kill_Zone'] = 1 if which_kz > 0 else 0
    
    # Minutes since KZ open
    if kz_start is not None:
        minutes_since = (hour - kz_start) * 60 + minute
        features['Minutes_Since_KZ_Open'] = minutes_since
    else:
        features['Minutes_Since_KZ_Open'] = 0
    
    # DST detection (simplified: March-November in Northern Hemisphere)
    month = current_time.month
    features['Is_Summer_DST'] = 1 if 3 <= month <= 10 else 0
    
    return features

# =============================================================================
# FEATURE EXTRACTION - GROUP 20: Session & Calendar Features
# =============================================================================

def extract_session_calendar_features(current_time: pd.Timestamp) -> Dict:
    """
    GROUP 20: Session & Calendar Features
    
    NO LEAKAGE: Based on current_time only (known at prediction time).
    """
    features = {}
    
    hour = current_time.hour
    
    # Session flags
    features['Is_Asia'] = 1 if 0 <= hour < 8 else 0
    features['Is_London'] = 1 if 7 <= hour < 16 else 0
    features['Is_NY'] = 1 if 12 <= hour < 21 else 0
    features['Is_London_NY_Overlap'] = 1 if 12 <= hour < 16 else 0
    features['Is_Dead_Zone'] = 1 if 21 <= hour or hour < 2 else 0
    
    # Day of week (1=Monday to 5=Friday)
    dow = current_time.dayofweek + 1
    features['Day_of_Week'] = min(dow, 5)  # Cap at 5 for weekends
    features['Is_Monday'] = 1 if dow == 1 else 0
    features['Is_Friday'] = 1 if dow == 5 else 0
    
    # Hour and minute of day
    features['Hour_of_Day'] = hour
    features['Minute_of_Day'] = hour * 60 + current_time.minute
    
    return features

# =============================================================================
# MAIN FEATURE EXTRACTION FUNCTION
# =============================================================================

def extract_features(df_1m: pd.DataFrame, current_time: pd.Timestamp) -> Dict:
    """
    Extract all features from 1-minute Forex data for open-of-candle prediction.
    
    Parameters
    ----------
    df_1m : pd.DataFrame
        DataFrame with columns [timestamp, open, high, low, close, tick_volume]
        indexed by timestamp (UTC), containing at least 5 years of 1-minute data.
    current_time : pd.Timestamp
        The exact open time of the 15m candle we want to predict.
    
    Returns
    -------
    dict
        Flat dictionary of all extracted features.
    
    NO LEAKAGE GUARANTEE
    --------------------
    - All features use ONLY closed candles BEFORE current_time
    - The current 15m candle has just opened - its OHLC is NOT available
    - Reference price: close of last closed 1m candle before current_time
    - For 5m and 1m intrabar features: only candles INSIDE the PREVIOUS 15m candle
    
    Performance Target: <100ms per call
    """
    features = {}
    
    # Ensure index is datetime
    if not isinstance(df_1m.index, pd.DatetimeIndex):
        if 'timestamp' in df_1m.columns:
            df_1m = df_1m.set_index('timestamp')
        df_1m.index = pd.to_datetime(df_1m.index)
    
    # =========================================================================
    # ASSERTION: Filter data to only BEFORE current_time (NO LEAKAGE)
    # =========================================================================
    df_1m_filtered = df_1m[df_1m.index < current_time].copy()
    
    if df_1m_filtered.empty:
        # Return empty features if no data
        return {'error': 'No data before current_time'}
    
    # =========================================================================
    # Reference price: close of last closed 1m candle
    # =========================================================================
    close_prev = df_1m_filtered['close'].iloc[-1]
    ref_price = close_prev  # Using close of last 1m as reference
    
    features['ref_price'] = ref_price
    features['close_prev'] = close_prev
    
    # =========================================================================
    # Resample to higher timeframes (only closed candles)
    # =========================================================================
    df_15m = resample_to_timeframe(df_1m_filtered, '15min', current_time)
    df_1h = resample_to_timeframe(df_1m_filtered, '1h', current_time)
    df_4h = resample_to_timeframe(df_1m_filtered, '4h', current_time)
    df_daily = resample_to_timeframe(df_1m_filtered, '1D', current_time)
    
    # =========================================================================
    # Calculate common metrics (NTR, MA ranges)
    # =========================================================================
    # NTR calculations
    ntr_15m = calculate_atr(df_15m, 14).iloc[-1] / close_prev if len(df_15m) > 14 and close_prev > 0 else 0.001
    ntr_1h = calculate_atr(df_1h, 14).iloc[-1] / close_prev if len(df_1h) > 14 and close_prev > 0 else 0.001
    ntr_4h = calculate_atr(df_4h, 14).iloc[-1] / close_prev if len(df_4h) > 14 and close_prev > 0 else 0.001
    ntr_daily = calculate_atr(df_daily, 14).iloc[-1] / close_prev if len(df_daily) > 14 and close_prev > 0 else 0.001
    
    # MA of 15m range (for normalization)
    if len(df_15m) > 20:
        ma_range_15m = (df_15m['high'] - df_15m['low']).tail(20).mean()
    else:
        ma_range_15m = (df_15m['high'] - df_15m['low']).mean() if len(df_15m) > 0 else 0.001
    
    # =========================================================================
    # GROUP 1: Session High/Low (Current & Previous)
    # =========================================================================
    session_features = extract_session_features(df_1m_filtered, current_time, ref_price, close_prev)
    features.update(session_features)
    
    # =========================================================================
    # GROUP 2: Previous Day Levels (PDH/PDL/PDC)
    # =========================================================================
    pd_features = extract_previous_day_features(df_1m_filtered, current_time, ref_price, close_prev, ntr_daily)
    features.update(pd_features)
    
    # =========================================================================
    # GROUP 3: Liquidity Sweep Features
    # =========================================================================
    sweep_features = extract_liquidity_sweep_features(df_15m, df_1m_filtered, current_time, 
                                                       session_features, pd_features, close_prev, ma_range_15m)
    features.update(sweep_features)
    
    # =========================================================================
    # GROUP 4: Swing High/Low & Market Structure
    # =========================================================================
    swing_features = extract_swing_features(df_15m, df_1h, df_4h, ref_price, close_prev, ntr_15m, ntr_1h, ntr_4h)
    features.update(swing_features)
    
    # =========================================================================
    # GROUP 5: Break of Structure (BoS) & CHoCH
    # =========================================================================
    bos_features = extract_bos_choch_features(df_15m, df_1h, df_4h, close_prev)
    features.update(bos_features)
    
    # =========================================================================
    # GROUP 6: Trend Lines
    # =========================================================================
    tl_features = extract_trend_line_features(df_15m, ref_price, close_prev, ma_range_15m)
    features.update(tl_features)
    
    # =========================================================================
    # GROUP 7: Fair Value Gap / Imbalance (15m)
    # =========================================================================
    fvg_features = extract_fvg_features(df_15m, ref_price, close_prev, ma_range_15m, ntr_15m)
    features.update(fvg_features)
    
    # =========================================================================
    # GROUP 8: 1m Candle Microstructure (INSIDE PREVIOUS 15m only)
    # =========================================================================
    micro_1m_features = extract_1m_microstructure_features(df_1m_filtered, current_time, close_prev)
    features.update(micro_1m_features)
    
    # =========================================================================
    # GROUP 9: 5m Candle Structure (INSIDE PREVIOUS 15m only)
    # =========================================================================
    structure_5m_features = extract_5m_structure_features(df_1m_filtered, df_15m, current_time)
    features.update(structure_5m_features)
    
    # =========================================================================
    # GROUP 10: Last 5 Closed 15m Candles
    # =========================================================================
    candle_15m_features = extract_15m_candle_features(df_15m)
    features.update(candle_15m_features)
    
    # =========================================================================
    # GROUP 11: Last 3 Closed 1h Candles
    # =========================================================================
    candle_1h_features = extract_1h_candle_features(df_1h, ref_price, close_prev, ntr_1h, current_time)
    features.update(candle_1h_features)
    
    # =========================================================================
    # GROUP 12: Last 3 Closed 4h Candles
    # =========================================================================
    candle_4h_features = extract_4h_candle_features(df_4h, ref_price, close_prev, ntr_4h, current_time)
    features.update(candle_4h_features)
    
    # =========================================================================
    # GROUP 13: Last 3 Closed Daily Candles
    # =========================================================================
    candle_daily_features = extract_daily_candle_features(df_daily, ref_price, close_prev, ntr_daily, current_time)
    features.update(candle_daily_features)
    
    # =========================================================================
    # GROUP 14: Multi-Timeframe Trend Alignment
    # =========================================================================
    mtf_features = extract_mtf_alignment_features(df_1h, df_4h, df_daily)
    features.update(mtf_features)
    
    # =========================================================================
    # GROUP 15: Chart Patterns (15m, closed candles only)
    # =========================================================================
    pattern_features = extract_chart_pattern_features(df_15m, ref_price, ntr_15m, close_prev)
    features.update(pattern_features)
    
    # =========================================================================
    # GROUP 16: EMA Features (15m and higher TFs)
    # =========================================================================
    ema_features = extract_ema_features(df_15m, df_1h, ref_price, close_prev, ma_range_15m, ntr_1h)
    features.update(ema_features)
    
    # =========================================================================
    # GROUP 17: RSI Features
    # =========================================================================
    rsi_features = extract_rsi_features(df_15m, df_1h, df_4h)
    features.update(rsi_features)
    
    # =========================================================================
    # GROUP 18: Volatility Features
    # =========================================================================
    vol_features = extract_volatility_features(df_1m_filtered, df_15m, df_1h, df_4h, df_daily, close_prev)
    features.update(vol_features)
    
    # =========================================================================
    # GROUP 19: Kill Zone & Session Time Features
    # =========================================================================
    kz_features = extract_kill_zone_features(current_time)
    features.update(kz_features)
    
    # =========================================================================
    # GROUP 20: Session & Calendar Features
    # =========================================================================
    cal_features = extract_session_calendar_features(current_time)
    features.update(cal_features)
    
    return features


# =============================================================================
# UTILITY FUNCTION: Get feature names
# =============================================================================

def get_feature_names() -> List[str]:
    """Return list of all feature names for documentation purposes."""
    # This is a placeholder - actual feature names are determined by the extraction
    # You can generate a dummy extraction to get all keys
    feature_groups = [
        # GROUP 1
        'Asia_High', 'Asia_Low', 'London_High', 'London_Low', 'NY_High', 'NY_Low',
        'Asia_High_dist', 'Asia_Low_dist', 'London_High_dist', 'London_Low_dist', 'NY_High_dist', 'NY_Low_dist',
        # GROUP 2
        'PDH1', 'PDL1', 'PDC1', 'PDH2', 'PDL2', 'PDC2', 'PDH3', 'PDL3', 'PDC3',
        # ... etc
    ]
    return feature_groups


if __name__ == '__main__':
    # Example usage / test
    print("Forex Feature Extraction Module")
    print("================================")
    print("Main function: extract_features(df_1m, current_time)")
    print("Returns a flat dictionary of ~200+ features")
    print()
    print("Usage:")
    print("  from features import extract_features")
    print("  features = extract_features(df_1m, pd.Timestamp('2024-01-15 10:00:00', tz='UTC'))")
