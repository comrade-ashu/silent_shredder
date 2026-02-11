import sys
import numpy as np
import os
import glob
import zlib
import struct

def write_png(filename, data):
    """
    Writes a numpy array (H, W, 3) to a PNG file using pure python (zlib + struct).
    """
    height, width, channels = data.shape
    if channels != 3:
        raise ValueError("Only RGB data supported")
        
    # PNG Signature
    png_sig = b'\x89PNG\r\n\x1a\n'
    
    # IHDR Chunk
    # Width, Height, BitDepth, ColorType, Compression, Filter, Interlace
    # ColorType 2 = Truecolor (RGB)
    ihdr_content = struct.pack('!I I B B B B B', width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack('!I', len(ihdr_content)) + b'IHDR' + ihdr_content
    ihdr += struct.pack('!I', zlib.crc32(b'IHDR' + ihdr_content) & 0xFFFFFFFF)
    
    # IDAT Chunk
    # Rows must be prepended with filter type (0 = None)
    # data is (H, W, 3)
    # We need to construct a byte buffer: Row0_Filter + Row0_Data + Row1_Filter + ...
    
    # Vectorized approach:
    # Reshape to (H, W*3)
    flat_rows = data.reshape(height, width * 3)
    
    # Prepend 0 byte to each row?
    # Create (H, 1) array of zeros
    filters = np.zeros((height, 1), dtype=np.uint8)
    
    # Concatenate
    raw_data = np.hstack([filters, flat_rows])
    
    # Compress
    compressed = zlib.compress(raw_data.tobytes())
    
    idat = struct.pack('!I', len(compressed)) + b'IDAT' + compressed
    idat += struct.pack('!I', zlib.crc32(b'IDAT' + compressed) & 0xFFFFFFFF)
    
    # IEND Chunk
    iend_content = b''
    iend = struct.pack('!I', len(iend_content)) + b'IEND' + iend_content
    iend += struct.pack('!I', zlib.crc32(b'IEND' + iend_content) & 0xFFFFFFFF)
    
    with open(filename, 'wb') as f:
        f.write(png_sig)
        f.write(ihdr)
        f.write(idat)
        f.write(iend)

def calculate_row_distance(row_a, row_b):
    """
    Calculates the dissimilarity between two rows.
    Metric: Sum of Squared Differences (Euclidean distance squared).
    """
    # Using float to avoid overflow during calculation
    diff = row_a.astype(float) - row_b.astype(float)
    return np.sum(diff**2)

def solve_permutation(shredded_data):
    """
    Reconstructs the original image by reordering rows based on visual continuity.
    Uses a minimal greedy strategy:
    Link closest rows that don't form a loop (unless complete) or invalid branches.
     Basically builds paths.
    """
    height, width, channels = shredded_data.shape
    print(f"Data Shape: {height}x{width}x{channels}")
    
    data = shredded_data.astype(np.float32)
    flat_rows = data.reshape(height, -1)
    
    # 1. Compute Distance Matrix (Efficiently)
    print("Computing distance matrix...")
    norms = np.sum(flat_rows**2, axis=1).reshape(-1, 1)
    gram = np.dot(flat_rows, flat_rows.T)
    dist_sq = norms + norms.T - 2 * gram
    
    # Avoid self-loops
    np.fill_diagonal(dist_sq, np.inf)
    
    # 2. Greedy Path Construction
    # We assume undirected logic due to symmetry (Top of B matching Bottom of A vs Bottom of B matching Top of C... wait)
    # Actually, visual continuity (gradient) usually means Row i fits before Row j better than Row j fits before Row i *if* there is a direction.
    # But with single-pixel rows, diff(A, B) = diff(B, A).
    # So we build a chain.
    
    print("Building path...")
    
    # Mask lower triangle to avoid duplicate edges
    mask = np.triu(np.ones_like(dist_sq, dtype=bool), k=1)
    xs, ys = np.where(mask)
    weights = dist_sq[xs, ys]
    
    # Sort
    sorted_indices = np.argsort(weights)
    
    # Union-Find
    parent = list(range(height))
    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]
    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j
            return True
        return False
        
    degree = np.zeros(height, dtype=int)
    adj = {}
    
    edges_count = 0
    for idx in sorted_indices:
        if edges_count >= height - 1:
            break
            
        u, v = xs[idx], ys[idx]
        
        # Add edge if degrees allow and no loop formed
        if degree[u] < 2 and degree[v] < 2:
            if find(u) != find(v):
                union(u, v)
                degree[u] += 1
                degree[v] += 1
                
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)
                
                edges_count += 1
    
    # 3. Find Start Node (Degree 1)
    endpoints = [n for n in range(height) if degree[n] == 1]
    print(f"Endpoints found: {endpoints}")
    
    if len(endpoints) == 0:
        # Fallback for cyclic or incomplete
        start_node = 0
    else:
        # We need to decide which endpoint is 'top'.
        # Heuristically, maybe the one with brighter pixels? Or generic visual cues.
        # But without knowledge, either order is valid for "continuity".
        start_node = endpoints[0]
        
    # Traverse
    path = [start_node]
    curr = start_node
    visited = {start_node}
    
    while len(path) < height:
        neighbors = adj.get(curr, [])
        found = False
        for n in neighbors:
            if n not in visited:
                path.append(n)
                visited.add(n)
                curr = n
                found = True
                break
        if not found:
            break
            
    return np.array(path)

if __name__ == "__main__":
    target_file = None
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
    else:
        # Locate file automatically if no argument provided
        files = glob.glob("shredded_level_*.npy") + ["shredded_data.npy"]
        for f in files:
            if os.path.exists(f):
                target_file = f
                break
            
    if not target_file:
        print("Error: No shredded data found/specified.")
        exit(1)
        
    print(f"Processing {target_file}...")
    data = np.load(target_file)
    
    permutation = solve_permutation(data)
    
    reconstructed = data[permutation]
    
    # Construct output filenames
    base_name = os.path.splitext(os.path.basename(target_file))[0]
    output_png = f"{base_name}_reconstructed.png"
    output_npy = f"{base_name}_data.npy"
    
    print("Saving PNG...")
    write_png(output_png, reconstructed)
    
    print("Saving NPY...")
    np.save(output_npy, reconstructed)
    
    print(f"Saved {output_png} and {output_npy}")

