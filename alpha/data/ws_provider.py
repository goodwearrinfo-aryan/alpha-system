"""
WebSocket Data Provider for real-time market data
Supports Binance Spot and Futures WebSocket streams
"""
import json
import threading
import time
from datetime import datetime
from typing import List, Callable, Optional
import logging

import websocket  # websocket-client


class BinanceWSProvider:
    """
    Binance WebSocket provider for real-time kline/candlestick data
    """
    
    def __init__(self, 
                 symbols: List[str],
                 callback: Callable[[dict], None],
                 interval: str = "1m",
                 is_futures: bool = False):
        """
        Initialize Binance WebSocket provider
        
        Args:
            symbols: List of trading symbols (e.g., ["BTCUSDT", "ETHUSDT"])
            callback: Function to call when a bar is received
            interval: Kline interval (1m, 5m, 15m, 1h, 1d, etc.)
            is_futures: Whether to use futures or spot endpoint
        """
        self.symbols = [s.upper().replace("-", "") for s in symbols]
        self.callback = callback
        self.interval = interval
        self.is_futures = is_futures
        self.logger = logging.getLogger(__name__)
        
        # WebSocket connection
        self.ws = None
        self.is_connected = False
        self.should_reconnect = True
        
        # For tracking last bar time to detect gaps
        self.last_bar_time = {}
        
        # Build WebSocket URL
        if is_futures:
            self.ws_url = "wss://fstream.binance.com/ws/"
        else:
            self.ws_url = "wss://stream.binance.com:9443/ws/"
            
        # Create stream names: symbol@interval
        self.streams = [f"{symbol.lower()}@{interval}" for symbol in self.symbols]
        self.stream_names = "/".join(self.streams)
        self.full_url = f"{self.ws_url}{self.stream_names}"
        
    def on_message(self, ws, message):
        """Handle incoming WebSocket message"""
        try:
            data = json.loads(message)
            
            # Handle kline/candlestick updates
            if 'k' in data:
                kline = data['k']
                
                # Extract bar data
                symbol = kline['s']  # Symbol
                timestamp = int(kline['t'])  # Start time
                open_price = float(kline['o'])
                high_price = float(kline['h'])
                low_price = float(kline['l'])
                close_price = float(kline['c'])
                volume = float(kline['v'])
                is_closed = kline['x']  # Whether this kline is closed
                
                # Only process closed bars to avoid duplicates/revisions
                if is_closed:
                    bar_data = {
                        'symbol': symbol,
                        'timestamp': timestamp,
                        'open': open_price,
                        'high': high_price,
                        'low': low_price,
                        'close': close_price,
                        'volume': volume
                    }
                    
                    # Call the callback with the bar data
                    self.callback(bar_data)
                    
        except Exception as e:
            self.logger.error(f"Error processing WebSocket message: {e}")
    
    def on_error(self, ws, error):
        """Handle WebSocket error"""
        self.logger.error(f"WebSocket error: {error}")
        self.is_connected = False
    
    def on_close(self, ws, close_status_code, close_msg):
        """Handle WebSocket close"""
        self.logger.info(f"WebSocket connection closed: {close_status_code} - {close_msg}")
        self.is_connected = False
        
        if self.should_reconnect:
            self.logger.info("Attempting to reconnect in 5 seconds...")
            time.sleep(5)
            self.connect()
    
    def on_open(self, ws):
        """Handle WebSocket open"""
        self.logger.info("WebSocket connection opened")
        self.is_connected = True
    
    def connect(self):
        """Establish WebSocket connection"""
        self.logger.info(f"Connecting to Binance WebSocket: {self.full_url}")
        
        self.ws = websocket.WebSocketApp(
            self.full_url,
            on_open=self.on_open,
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close
        )
        
        # Run in a separate thread
        ws_thread = threading.Thread(target=self.ws.run_forever)
        ws_thread.daemon = True
        ws_thread.start()
        
        # Wait a bit for connection to establish
        timeout = 10
        start_time = time.time()
        while not self.is_connected and (time.time() - start_time) < timeout:
            time.sleep(0.1)
            
        if not self.is_connected:
            raise ConnectionError("Failed to establish WebSocket connection")
    
    def disconnect(self):
        """Close WebSocket connection"""
        self.should_reconnect = False
        if self.ws:
            self.ws.close()
        self.is_connected = False
        self.logger.info("WebSocket connection closed")


class BybitWSProvider:
    """
    Bybit WebSocket provider for real-time kline/candlestick data
    Similar structure to Binance but different endpoint and message format
    """
    
    def __init__(self, 
                 symbols: List[str],
                 callback: Callable[[dict], None],
                 interval: str = "1",
                 is_testnet: bool = False):
        """
        Initialize Bybit WebSocket provider
        
        Args:
            symbols: List of trading symbols (e.g., ["BTCUSDT", "ETHUSDT"])
            callback: Function to call when a bar is received
            interval: Kline interval in minutes (1, 5, 15, 60, D, etc.)
            is_testnet: Whether to use testnet endpoint
        """
        self.symbols = [s.upper().replace("-", "") for s in symbols]
        self.callback = callback
        self.interval = str(interval)  # Bybit expects string
        self.is_testnet = is_testnet
        self.logger = logging.getLogger(__name__)
        
        # WebSocket connection
        self.ws = None
        self.is_connected = False
        self.should_reconnect = True
        
        # Build WebSocket URL
        if is_testnet:
            self.ws_url = "wss://stream-testnet.bybit.com/v5/public/linear"
        else:
            self.ws_url = "wss://stream.bybit.com/v5/public/linear"
            
        # Bybit uses subscription model
        self.subscription_msg = {
            "op": "subscribe",
            "args": [f"kline.{self.interval}.{symbol}" for symbol in self.symbols]
        }
        
    def on_message(self, ws, message):
        """Handle incoming WebSocket message"""
        try:
            data = json.loads(message)
            
            # Handle kline/candlestick updates
            if data.get("topic", "").startswith("kline."):
                kline_data = data.get("data", {})
                if kline_data:
                    # Bybit sends array of kline objects (usually just one)
                    for kline in kline_data if isinstance(kline_data, list) else [kline_data]:
                        symbol = kline['symbol']
                        timestamp = int(kline['start'])  # Start time in milliseconds
                        open_price = float(kline['open'])
                        high_price = float(kline['high'])
                        low_price = float(kline['low'])
                        close_price = float(kline['close'])
                        volume = float(kline['volume'])
                        is_closed = kline['confirm']  # Whether this kline is confirmed/closed
                        
                        # Only process confirmed bars
                        if is_closed:
                            bar_data = {
                                'symbol': symbol,
                                'timestamp': timestamp,
                                'open': open_price,
                                'high': high_price,
                                'low': low_price,
                                'close': close_price,
                                'volume': volume
                            }
                            
                            # Call the callback with the bar data
                            self.callback(bar_data)
                            
        except Exception as e:
            self.logger.error(f"Error processing Bybit WebSocket message: {e}")
    
    def on_error(self, ws, error):
        """Handle WebSocket error"""
        self.logger.error(f"WebSocket error: {error}")
        self.is_connected = False
    
    def on_close(self, ws, close_status_code, close_msg):
        """Handle WebSocket close"""
        self.logger.info(f"WebSocket connection closed: {close_status_code} - {close_msg}")
        self.is_connected = False
        
        if self.should_reconnect:
            self.logger.info("Attempting to reconnect in 5 seconds...")
            time.sleep(5)
            self.connect()
    
    def on_open(self, ws):
        """Handle WebSocket open"""
        self.logger.info("WebSocket connection opened")
        self.is_connected = True
        
        # Send subscription message
        if self.ws:
            self.ws.send(json.dumps(self.subscription_msg))
    
    def connect(self):
        """Establish WebSocket connection"""
        self.logger.info(f"Connecting to Bybit WebSocket: {self.ws_url}")
        
        self.ws = websocket.WebSocketApp(
            self.ws_url,
            on_open=self.on_open,
            on_message=self.on_message,
            on_error=self.on_error,
            on_close=self.on_close
        )
        
        # Run in a separate thread
        ws_thread = threading.Thread(target=self.ws.run_forever)
        ws_thread.daemon = True
        ws_thread.start()
        
        # Wait a bit for connection to establish
        timeout = 10
        start_time = time.time()
        while not self.is_connected and (time.time() - start_time) < timeout:
            time.sleep(0.1)
            
        if not self.is_connected:
            raise ConnectionError("Failed to establish WebSocket connection")
    
    def disconnect(self):
        """Close WebSocket connection"""
        self.should_reconnect = False
        if self.ws:
            self.ws.close()
        self.is_connected = False
        self.logger.info("WebSocket connection closed")