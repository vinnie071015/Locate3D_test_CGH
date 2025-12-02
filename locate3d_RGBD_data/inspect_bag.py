import struct
from pathlib import Path
from rosbags.highlevel import AnyReader

# ================= CONFIGURATION =================
BAG_FILE = Path("/home/chart123/Code/SUTD/locate_3d_test/locate3d_test/bag_files/20251110_173337.bag")
# =================================================

def manual_peek(rawdata):
    """
    Manually looks at binary bytes to find Resolution and Encoding
    without triggering the crash.
    """
    try:
        offset = 0
        # 1. Skip Standard Header (Seq, Stamp) = 12 bytes
        offset += 12 
        
        # 2. Skip Frame ID String
        (fname_len,) = struct.unpack_from('<I', rawdata, offset)
        offset += 4 + fname_len

        # 3. Read Height and Width (This is what we want to see)
        height, width = struct.unpack_from('<II', rawdata, offset)
        offset += 8
        
        # 4. Read Encoding String
        (enc_len,) = struct.unpack_from('<I', rawdata, offset)
        offset += 4
        encoding = rawdata[offset:offset+enc_len].decode('utf-8', 'ignore')
        
        return width, height, encoding
    except:
        return 0, 0, "Unknown"

def main():
    print(f"FILE: {BAG_FILE.name}")
    print("="*60)

    if not BAG_FILE.exists():
        print("File not found.")
        return

    with AnyReader([BAG_FILE]) as reader:
        # --- PART 1: SHOW FORMAT (Topics) ---
        print(f"{'TOPIC NAME':<50} | {'TYPE':<30} | {'COUNT'}")
        print("-" * 100)
        
        connections = reader.connections
        topic_counts = {c.topic: 0 for c in connections}
        
        # Count quickly
        for c, _, _ in reader.messages():
            topic_counts[c.topic] += 1

        for c in connections:
            print(f"{c.topic:<50} | {c.msgtype:<30} | {topic_counts[c.topic]}")

        print("\n" + "="*60)
        print("DATA EXAMPLES (First Frame Only)")
        print("="*60)

        # --- PART 2: SHOW EXAMPLES ---
        # We only look for the image data topics to show examples
        targets = [
            "/device_0/sensor_1/Color_0/image/data", 
            "/device_0/sensor_0/Depth_0/image/data"
        ]
        
        seen = set()

        for connection, timestamp, rawdata in reader.messages():
            if connection.topic in targets and connection.topic not in seen:
                print(f"\nTOPIC: {connection.topic}")
                print(f"  -> Timestamp: {timestamp} (ns)")
                print(f"  -> Raw Size:  {len(rawdata)} bytes")
                
                # Try standard decode first
                try:
                    msg = reader.deserialize(rawdata, connection.msgtype)
                    print(f"  -> Status:    ✅ Standard ROS format OK")
                    print(f"  -> Data:      {msg.width}x{msg.height} | {msg.encoding}")
                except Exception as e:
                    # If it fails, peek manually
                    print(f"  -> Status:    ⚠️ Non-Standard (Padding detected)")
                    w, h, enc = manual_peek(rawdata)
                    print(f"  -> [Manual Read] Resolution: {w} x {h}")
                    print(f"  -> [Manual Read] Encoding:   {enc}")

                seen.add(connection.topic)
            
            # Stop if we have seen both
            if len(seen) >= len(targets):
                break

if __name__ == "__main__":
    main()