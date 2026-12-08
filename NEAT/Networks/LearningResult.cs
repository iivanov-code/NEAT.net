using System.Runtime.InteropServices;

namespace NEAT.Net.Networks
{
    /// <summary>
    /// How the training of a network went
    /// </summary>
    /// <param name="Epochs">Epochs trained; fewer than <see cref="LifetimeLearningSettings.Epochs"/> when the
    /// target loss was reached</param>
    /// <param name="Loss">Mean loss of the last epoch, measured while training; NaN when nothing was trained</param>
    [StructLayout(LayoutKind.Auto)]
    public readonly record struct LearningResult(int Epochs, float Loss);
}
