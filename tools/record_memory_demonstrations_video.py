"""Record the same BC demonstration JSONL alongside a synchronized H.264 video."""

if __package__:
    from .record_memory_demonstrations import main
else:
    from record_memory_demonstrations import main


if __name__ == '__main__':
    main(with_video=True)
