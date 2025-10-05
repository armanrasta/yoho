import argparse
import torch
import matplotlib.pyplot as plt
import numpy as np
from yoho.detector import AudioEventDetector
import librosa
import librosa.display
import os

def visualize_detections(audio_path, detections, save_path='detection_results.png'):
    """Visualize audio waveform with detected events"""
    # Load audio
    audio, sr = librosa.load(audio_path, sr=22050)
    duration = len(audio) / sr
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot waveform
    times = np.linspace(0, duration, len(audio))
    ax1.plot(times, audio, alpha=0.6)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Audio Waveform with Detected Events')
    ax1.grid(True, alpha=0.3)
    
    # Plot detected events
    colors = plt.cm.Set3(np.linspace(0, 1, len(detections)))
    for i, det in enumerate(detections):
        ax1.axvspan(det['start_time'], det['end_time'], alpha=0.3, color=colors[i],
                   label=f"Class {det['class_id']} (conf: {det['confidence']:.2f})")
    
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot spectrogram
    spectrogram = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=64)
    spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)
    librosa.display.specshow(spectrogram_db, x_axis='time', y_axis='mel', sr=sr, ax=ax2)
    ax2.set_title('Mel Spectrogram')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Frequency (Hz)')
    
    # Add event rectangles to spectrogram
    for i, det in enumerate(detections):
        ax2.axvspan(det['start_time'], det['end_time'], alpha=0.3, color=colors[i])
    
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Detection results saved to: {save_path}")

def main():
    parser = argparse.ArgumentParser(description='Detect Audio Events with YOHO')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--audio_path', type=str, required=True, help='Path to audio file for detection')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of audio event classes')
    parser.add_argument('--confidence_thresh', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--nms_thresh', type=float, default=0.4, help='NMS threshold')
    parser.add_argument('--visualize', action='store_true', help='Visualize detection results')
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory for results')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create detector
    print("Loading YOHO model...")
    detector = AudioEventDetector(
        args.model_path, 
        args.num_classes,
        confidence_thresh=args.confidence_thresh,
        nms_thresh=args.nms_thresh
    )
    
    # Detect events
    print(f"Processing audio: {args.audio_path}")
    detections = detector.detect_events(args.audio_path)
    
    # Print results
    print(f"\nFound {len(detections)} events:")
    for i, det in enumerate(detections):
        print(f"Event {i+1}: Class {det['class_id']} "
              f"from {det['start_time']:.2f}s to {det['end_time']:.2f}s "
              f"(confidence: {det['confidence']:.3f}, "
              f"class confidence: {det['class_confidence']:.3f})")
    
    # Save results to file
    results_file = os.path.join(args.output_dir, 'detection_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"Detection results for: {args.audio_path}\n")
        f.write(f"Total events detected: {len(detections)}\n\n")
        for i, det in enumerate(detections):
            f.write(f"Event {i+1}:\n")
            f.write(f"  Class: {det['class_id']}\n")
            f.write(f"  Time: {det['start_time']:.2f}s - {det['end_time']:.2f}s\n")
            f.write(f"  Duration: {det['end_time'] - det['start_time']:.2f}s\n")
            f.write(f"  Detection confidence: {det['confidence']:.3f}\n")
            f.write(f"  Class confidence: {det['class_confidence']:.3f}\n")
            f.write(f"  Grid scale: {det['grid_scale']}\n\n")
    
    print(f"\nDetailed results saved to: {results_file}")
    
    # Visualize if requested
    if args.visualize and detections:
        viz_path = os.path.join(args.output_dir, 'detection_visualization.png')
        visualize_detections(args.audio_path, detections, viz_path)

if __name__ == "__main__":
    main()