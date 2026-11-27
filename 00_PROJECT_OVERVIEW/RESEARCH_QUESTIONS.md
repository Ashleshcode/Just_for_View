# Research questions

1. How accurately can a full-FOV U-Net with L1+SSIM reconstruct HN CT HU from MRI on a frozen A/C split?
2. Where do residual errors concentrate (air / soft tissue / bone / dense bone; centre A vs C)?
3. Do denser-bone auxiliary losses or native-patch training improve bone metrics without harming soft tissue?
4. Does an Option B occupancy/intensity pilot justify progression under predeclared G4/G5 gates?
5. Can a frozen-V1-preserving residual refiner or bone-core refiner reduce bone error under soft-tissue guardrails?
6. What infrastructure is still missing for expert-supervised CT vs sCT dose recalculation?

**Non-questions for this archive:** claiming clinical deployability; claiming completed dosimetry; treating outline masks as RT structures.
