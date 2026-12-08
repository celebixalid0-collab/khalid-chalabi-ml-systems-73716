# Lab 09 Benchmark Protocol (Khalid Chalabi, 73716)

- **Student:** Khalid Chalabi (73716)
- **Workload:** single-image Fashion-MNIST inference with the distilled KhalidStudentCNN
- **Warmup Calls:** 10
- **Latency Repetitions:** 100
- **Seed:** 42
- **Conditions:** CPU, one PyTorch intra-op thread, AC power; background applications remained open, so OS scheduling may affect timings
- **Test Images:** 10000
- **Batch Throughput Repetitions:** 20

Protocol parameters were persisted prior to running measurements in `results/`.
