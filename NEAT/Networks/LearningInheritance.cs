namespace NEAT.Net.Networks
{
    /// <summary>
    /// What a genome keeps of what its network learned during its evaluation
    /// </summary>
    public enum LearningInheritance
    {
        /// <summary>
        /// The trained weights are written back into the genome, so offspring start from what their parents learned
        /// </summary>
        Lamarckian = 0,

        /// <summary>
        /// The genome keeps the weights it was born with; only the fitness reflects what its network could learn
        /// (the Baldwin effect: evolution favours genomes that learn well rather than genomes that already know)
        /// </summary>
        Baldwinian = 1
    }
}
